//! The `AVFoundation` player of Apple platforms.
//!
//! Each video plays in an `AVPlayer`, which `AVFoundation` steps on the main
//! thread: the player, its items and their status live on the main queue,
//! which applies the [`VideoPlayer`]'s commands and loops the video at its
//! end. A thread of the video's own polls the current item's
//! `AVPlayerItemVideoOutput`, which any thread may read, for new frames. An
//! `AVAssetResourceLoader` delegate serves the video's bytes from a
//! [`ByteSource`] on a serial queue, so they go through the map's storage.
//!
//! A process whose main thread doesn't run its run loop, such as a test or a
//! command-line render, never plays a video: the player reports that
//! through the source's [`FrameSink`] once the main queue has been idle for
//! [`MAIN_QUEUE_TIMEOUT`].

#![expect(unsafe_code, reason = "AVFoundation through objc2 is the FFI here")]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

use block2::RcBlock;
use dispatch2::{DispatchQueue, DispatchQueueAttr, DispatchRetained};
use mln_engine::storage::FileSource;
use mln_engine::video::{
    ByteSource, CpuPlane, FrameSink, GpuFrame, OpenRequest, VideoFrame, VideoPixels, VideoPlayer, VideoPlayers,
    YuvColor, YuvMatrix, YuvRange,
};
use mln_gfx::Size;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, NSObject, NSObjectProtocol, ProtocolObject};
use objc2::{AllocAnyThread, DefinedClass, MainThreadMarker, define_class, msg_send, sel};
use objc2_av_foundation::{
    AVAssetResourceLoader, AVAssetResourceLoaderDelegate, AVAssetResourceLoadingRequest, AVMediaTypeVideo, AVPlayer,
    AVPlayerItem, AVPlayerItemStatus, AVPlayerItemVideoOutput, AVURLAsset,
};
use objc2_core_foundation::CFString;
use objc2_core_media::{CMTime, CMTimeFlags, kCMTimeZero};
use objc2_core_video::{
    CVPixelBuffer, CVPixelBufferGetBaseAddressOfPlane, CVPixelBufferGetBytesPerRowOfPlane, CVPixelBufferGetHeight,
    CVPixelBufferGetHeightOfPlane, CVPixelBufferGetPixelFormatType, CVPixelBufferGetPlaneCount, CVPixelBufferGetWidth,
    CVPixelBufferIsPlanar, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress,
    kCVImageBufferYCbCrMatrix_ITU_R_601_4, kCVImageBufferYCbCrMatrix_ITU_R_2020, kCVImageBufferYCbCrMatrixKey,
    kCVPixelBufferIOSurfacePropertiesKey, kCVPixelBufferMetalCompatibilityKey, kCVPixelBufferPixelFormatTypeKey,
    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVReturnSuccess,
};
use objc2_foundation::{
    NSData, NSDictionary, NSError, NSLocalizedDescriptionKey, NSNumber, NSString, NSURL, ns_string,
};
use parking_lot::Mutex;

/// The scheme of the URLs that the resource loader serves: `AVFoundation`
/// asks the delegate for the bytes of URLs of schemes it doesn't load.
const SCHEME: &str = "mln-video";
/// How often the frame thread polls before it knows the video's frame
/// rate, and how often it steps the player on the main queue.
const DEFAULT_POLL: Duration = Duration::from_millis(16);
/// The bounds of the poll interval, half a frame of the video.
const MIN_POLL: Duration = Duration::from_millis(4);
const MAX_POLL: Duration = Duration::from_millis(50);
/// How long the main queue may take to open the video before the player
/// gives up on it.
const MAIN_QUEUE_TIMEOUT: Duration = Duration::from_secs(5);
/// The most bytes that one response to a data request holds.
const RESPONSE_BYTES: usize = 256 * 1024;

unsafe extern "C" {
    /// The host clock that `itemTimeForMachAbsoluteTime:` maps, from
    /// libSystem.
    fn mach_absolute_time() -> u64;
}

/// The players of Apple platforms, on `AVFoundation`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AvFoundationPlayers;

impl VideoPlayers for AvFoundationPlayers {
    fn open(&self, request: OpenRequest) -> Result<Box<dyn VideoPlayer>, String> {
        let OpenRequest { urls, file_source, frames, .. } = request;
        if urls.is_empty() {
            return Err("a video source without URLs".to_owned());
        }
        let file_source = file_source.ok_or_else(|| "AVFoundation video playback requires a file source".to_owned())?;
        let shared = Arc::new(Shared {
            frames,
            phase: Mutex::new(Phase::Opening),
            stepping: AtomicBool::new(false),
            published_any_frame: AtomicBool::new(false),
            ready: AtomicBool::new(false),
            source: Mutex::default(),
            output: Mutex::default(),
            video: Mutex::default(),
        });
        let thread = std::thread::Builder::new()
            .name("mln-video".to_owned())
            .spawn({
                let shared = Arc::clone(&shared);
                move || {
                    poll_frames(&shared);
                    shared.cancel_source();
                    on_main(move |_| {
                        let video = shared.video.lock().take();
                        if let Some(Confined(mut video)) = video {
                            video.detach_item(&shared);
                        }
                    });
                }
            })
            .map_err(|error| format!("no thread for the video player: {error}"))?;
        let wake = thread.thread().clone();
        let opening = Arc::clone(&shared);
        let worker = wake.clone();
        on_main(move |mtm| {
            {
                let mut phase = opening.phase.lock();
                if *phase != Phase::Opening {
                    return;
                }
                *phase = Phase::Playing;
            }
            let mut video = Video::new(mtm, urls, file_source, worker);
            video.open_next(&opening);
            *opening.video.lock() = Some(Confined(video));
        });
        shared.frames.on_gpu_frames_refused(move |_| wake.unpark());
        Ok(Box::new(AvFoundationPlayer { shared, thread: Some(thread) }))
    }
}

/// Runs `work` on the main queue, after the work queued there before.
fn on_main(work: impl FnOnce(MainThreadMarker) + Send + 'static) {
    DispatchQueue::main().exec_async(move || {
        super::callback((), || {
            // SAFETY: the main queue runs on the main thread.
            let mtm = unsafe { MainThreadMarker::new_unchecked() };
            autoreleasepool(|_| work(mtm));
        });
    });
}

/// A value that blocks of one serial queue alone touch and drop: the main
/// queue for the player (`Shared::video`), a loader's queue for the loader
/// that a closed item lets go of.
struct Confined<T>(T);

// SAFETY: as above: one queue's blocks reach the value, one at a time.
unsafe impl<T> Send for Confined<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for Confined<T> {}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Opening,
    Playing,
    Paused,
    Closed,
}

/// What the player's handle, its frame thread and the main queue share.
struct Shared {
    frames: FrameSink,
    phase: Mutex<Phase>,
    /// Whether a step of the player waits on the main queue.
    stepping: AtomicBool,
    /// After the first frame, a failure ends playback instead of trying another URL.
    published_any_frame: AtomicBool,
    /// Whether the current item is ready to play, which a step finds out. Its
    /// first frame can come before.
    ready: AtomicBool,
    /// The active URL attempt's byte source, cancelled when replaced or closed.
    source: Mutex<Option<Arc<ByteSource>>>,
    /// The current item's output, which the frame thread polls.
    output: Mutex<Option<Output>>,
    /// The player, on the main queue.
    video: Mutex<Option<Confined<Video>>>,
}

/// An item's video output, which any thread may poll for frames.
struct Output(Retained<AVPlayerItemVideoOutput>);

// SAFETY: AVPlayerItemVideoOutput's frame methods are for any thread, such
// as a display link's; the frame thread calls nothing else.
unsafe impl Send for Output {}

impl Shared {
    fn cancel_source(&self) {
        let source = self.source.lock().take();
        if let Some(source) = source {
            source.cancel();
        }
    }

    fn closed(&self) -> bool {
        *self.phase.lock() == Phase::Closed
    }

    fn fail(&self, message: impl AsRef<str>) {
        *self.phase.lock() = Phase::Closed;
        self.frames.fail(message);
    }

    /// Runs `step` on the video on the main queue, unless it closed.
    fn on_video(self: &Arc<Shared>, step: impl FnOnce(&mut Video, &Arc<Shared>) + Send + 'static) {
        let shared = Arc::clone(self);
        on_main(move |_| {
            if shared.closed() {
                return;
            }
            let mut video = shared.video.lock().take();
            if let Some(Confined(video)) = &mut video {
                step(video, &shared);
            }
            *shared.video.lock() = video;
        });
    }
}

/// A playing video, until the handle drops.
struct AvFoundationPlayer {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl VideoPlayer for AvFoundationPlayer {
    fn play(&mut self) {
        self.shared.on_video(|video, shared| video.play(shared, true));
    }

    fn pause(&mut self) {
        self.shared.on_video(|video, shared| video.play(shared, false));
    }

    fn seek(&mut self, position: Duration) {
        self.shared.on_video(move |video, shared| video.seek_to(shared, position));
    }
}

impl Drop for AvFoundationPlayer {
    /// Stops the video: ends its reads, joins its frame thread, and has the
    /// main queue let go of the player, without waiting for it.
    fn drop(&mut self) {
        *self.shared.phase.lock() = Phase::Closed;
        if let Some(thread) = self.thread.take() {
            thread.thread().unpark();
            let _ = thread.join();
        }
    }
}

/// The frame thread: steps the player on the main queue and sends each new
/// frame of its output, until the player closes.
fn poll_frames(shared: &Arc<Shared>) {
    let started = Instant::now();
    let mut phase = shared.phase.lock();
    while *phase == Phase::Opening {
        let Some(remaining) = MAIN_QUEUE_TIMEOUT.checked_sub(started.elapsed()) else {
            *phase = Phase::Closed;
            drop(phase);
            shared.frames.fail("AVFoundation needs a running main thread run loop to open a video");
            return;
        };
        drop(phase);
        std::thread::park_timeout(remaining);
        phase = shared.phase.lock();
    }
    drop(phase);
    let mut last_time: Option<f64> = None;
    let mut last_gpu: Option<(Retained<CVPixelBuffer>, Option<f64>)> = None;
    let mut poll = DEFAULT_POLL;
    while !shared.closed() {
        if !shared.stepping.swap(true, Ordering::Relaxed) {
            shared.on_video(|video, shared| {
                video.step(shared);
                shared.stepping.store(false, Ordering::Relaxed);
            });
        }
        autoreleasepool(|_| {
            // A renderer that refused the last frame sent on the GPU gets
            // it again in memory, as a paused video sends no other.
            let refused = shared.frames.gpu_frames_refused();
            let resent = if refused { last_gpu.take() } else { None };
            let Some((buffer, time)) = new_buffer(shared).or(resent) else {
                return;
            };
            if let (Some(time), Some(last)) = (time, last_time)
                && time > last
            {
                poll = Duration::from_secs_f64((time - last) / 2.0).clamp(MIN_POLL, MAX_POLL);
            }
            last_time = time;
            last_gpu = (!refused).then(|| (Retained::clone(&buffer), time));
            match frame(buffer, time, !refused) {
                Ok(frame) if !shared.closed() => {
                    shared.published_any_frame.store(true, Ordering::Release);
                    shared.frames.push(frame);
                }
                Ok(_) => {}
                Err(message) => shared.fail(message),
            }
        });
        // A paused player needs its first frame and the steps until its item
        // is ready, which seek where asked before. Then only seek completion,
        // resume, GPU refusal or shutdown can require another read.
        let phase = *shared.phase.lock();
        match phase {
            Phase::Closed => return,
            Phase::Paused
                if shared.published_any_frame.load(Ordering::Acquire) && shared.ready.load(Ordering::Acquire) =>
            {
                std::thread::park();
            }
            _ => std::thread::park_timeout(poll),
        }
    }
}

/// The output's image for now and its time, if it's one not sent yet.
fn new_buffer(shared: &Shared) -> Option<(Retained<CVPixelBuffer>, Option<f64>)> {
    let output = shared.output.lock();
    let Output(output) = output.as_ref()?;
    // SAFETY: the output's frame methods, for any thread, with a valid
    // pointer for the time of the image.
    unsafe {
        let now = output.itemTimeForMachAbsoluteTime(mach_absolute_time().cast_signed());
        if !output.hasNewPixelBufferForItemTime(now) {
            return None;
        }
        let mut shown = now;
        let buffer = output.copyPixelBufferForItemTime_itemTimeForDisplay(now, &raw mut shown)?;
        Some((buffer, seconds(shown)))
    }
}

/// The URL being opened or played.
struct Item {
    item: Retained<AVPlayerItem>,
    /// The loader of a URL read through the map's storage, and its queue.
    loader: (Retained<Loader>, DispatchRetained<DispatchQueue>),
}

impl Item {
    /// Lets go of the item. Its loader goes once its queue finishes what
    /// it serves.
    fn close(self) {
        let (loader, queue) = self.loader;
        let loader = Confined(loader);
        queue.exec_async(move || {
            super::callback((), || drop(loader));
        });
    }
}

/// A video's player and its state, on the main queue.
struct Video {
    mtm: MainThreadMarker,
    player: Retained<AVPlayer>,
    urls: std::vec::IntoIter<String>,
    file_source: Arc<dyn FileSource>,
    item: Option<Item>,
    worker: Thread,
    /// A seek asked for before the item was ready.
    pending_seek: Option<Duration>,
}

impl Video {
    fn new(mtm: MainThreadMarker, urls: Vec<String>, file_source: Arc<dyn FileSource>, worker: Thread) -> Video {
        // SAFETY: an empty player, which plays nothing yet.
        let player = unsafe { AVPlayer::playerWithPlayerItem(None, mtm) };
        // SAFETY: plain property setters, the second one where the OS has
        // it.
        unsafe {
            player.setMuted(true);
            // A map's video is no reason to keep the display awake.
            if player.respondsToSelector(sel!(setPreventsDisplaySleepDuringVideoPlayback:)) {
                player.setPreventsDisplaySleepDuringVideoPlayback(false);
            }
        }
        Video { mtm, player, urls: urls.into_iter(), file_source, item: None, worker, pending_seek: None }
    }

    fn detach_item(&mut self, shared: &Shared) {
        shared.cancel_source();
        shared.ready.store(false, Ordering::Release);
        if let Some(item) = self.item.take() {
            item.close();
        }
        *shared.output.lock() = None;
        // SAFETY: the player drops its item.
        unsafe { self.player.replaceCurrentItemWithPlayerItem(None) };
    }

    /// Opens the next URL, or reports that none plays.
    fn open_next(&mut self, shared: &Shared) {
        self.detach_item(shared);
        for url in self.urls.by_ref() {
            let source = Arc::new(ByteSource::new(Arc::clone(&self.file_source), &url));
            let Some((item, output)) = Self::open(self.mtm, &url, &source) else {
                continue;
            };
            *shared.source.lock() = Some(source);
            let phase = *shared.phase.lock();
            if phase == Phase::Closed {
                shared.cancel_source();
                item.close();
                return;
            }
            // SAFETY: the player takes the item on the main queue.
            unsafe {
                self.player.replaceCurrentItemWithPlayerItem(Some(&item.item));
                if phase == Phase::Playing {
                    self.player.play();
                }
            }
            *shared.output.lock() = Some(Output(output));
            self.item = Some(item);
            self.worker.unpark();
            return;
        }
        shared.fail("no URL of the video plays");
        self.worker.unpark();
    }

    fn open(
        mtm: MainThreadMarker,
        url: &str,
        source: &Arc<ByteSource>,
    ) -> Option<(Item, Retained<AVPlayerItemVideoOutput>)> {
        let extension = extension(url);
        let dot = if extension.is_empty() { "" } else { "." };
        let loader_url = format!("{SCHEME}://video/video{dot}{extension}");
        let ns_url = NSURL::URLWithString(&NSString::from_str(&loader_url))?;
        // SAFETY: a URL asset of a valid URL, without options.
        let asset = unsafe { AVURLAsset::URLAssetWithURL_options(&ns_url, None) };
        let loader = Loader::new(Arc::clone(source), content_type(extension));
        let queue = DispatchQueue::new("mln-video-loader", DispatchQueueAttr::SERIAL);
        // SAFETY: the item keeps the delegate, which the loader holds
        // weakly, and the queue, alive.
        unsafe {
            asset.resourceLoader().setDelegate_queue(Some(ProtocolObject::from_ref(&*loader)), Some(&queue));
        }
        // SAFETY: an item of the asset, on the main thread.
        let item = unsafe { AVPlayerItem::playerItemWithAsset(&asset, mtm) };
        let output = video_output();
        // SAFETY: a new output, of no item yet.
        unsafe { item.addOutput(&output) };
        Some((Item { item, loader: (loader, queue) }, output))
    }

    fn play(&self, shared: &Shared, playing: bool) {
        {
            let mut phase = shared.phase.lock();
            if *phase == Phase::Closed {
                return;
            }
            *phase = if playing { Phase::Playing } else { Phase::Paused };
        }
        self.worker.unpark();
        // SAFETY: plays or pauses the current item, or the next one once
        // ready.
        unsafe {
            if playing {
                self.player.play();
            } else {
                self.player.pause();
            }
        }
    }

    fn seek_to(&mut self, shared: &Shared, position: Duration) {
        if shared.ready.load(Ordering::Acquire) {
            self.seek(position);
        } else {
            self.pending_seek = Some(position);
            self.worker.unpark();
        }
    }

    /// Seeks to the frame at `position`, exactly, so that a paused video
    /// shows that frame.
    fn seek(&self, position: Duration) {
        let worker = self.worker.clone();
        let completed = RcBlock::new(move |_: objc2::runtime::Bool| {
            super::callback((), || worker.unpark());
        });
        // SAFETY: valid times and a sendable block holding only the thread handle.
        unsafe {
            let time = CMTime::with_seconds(position.as_secs_f64(), 600);
            self.player.seekToTime_toleranceBefore_toleranceAfter_completionHandler(
                time,
                kCMTimeZero,
                kCMTimeZero,
                &completed,
            );
        }
    }

    /// Follows the item's status: tries the next URL once it fails, seeks
    /// where asked once it's ready, and loops it at its end.
    fn step(&mut self, shared: &Shared) {
        let Some(item) = &self.item else {
            return;
        };
        // SAFETY: property reads of the item.
        let status = unsafe { item.item.status() };
        if status == AVPlayerItemStatus::Failed {
            if shared.published_any_frame.load(Ordering::Acquire) {
                // Native descriptions and the source URL can contain credentials.
                // SAFETY: property read of the failed item on the main queue.
                let message = unsafe { item.item.error() }.map_or_else(
                    || "AVFoundation video playback failed".to_owned(),
                    |error| format!("AVFoundation video playback failed (error {})", error.code()),
                );
                shared.fail(message);
                self.worker.unpark();
            } else {
                self.open_next(shared);
            }
            return;
        }
        if status != AVPlayerItemStatus::ReadyToPlay {
            return;
        }
        if !shared.ready.load(Ordering::Acquire) {
            if !has_video_track(&item.item) {
                self.open_next(shared);
                return;
            }
            if let Some(position) = self.pending_seek.take() {
                self.seek(position);
            }
            shared.ready.store(true, Ordering::Release);
        }
        let Some(item) = &self.item else {
            return;
        };
        // SAFETY: property reads of the item and the player.
        let (now, duration, rate) = unsafe { (item.item.currentTime(), item.item.duration(), self.player.rate()) };
        let ended = seconds(duration).is_some_and(|end| seconds(now).is_some_and(|time| time >= end));
        if rate == 0.0 && ended && *shared.phase.lock() == Phase::Playing {
            self.seek(Duration::ZERO);
            // SAFETY: plays the item again from its start.
            unsafe { self.player.play() };
        }
    }
}

/// Whether `item` has at least one enabled video track.
fn has_video_track(item: &AVPlayerItem) -> bool {
    // SAFETY: `tracks`, `isEnabled`, `assetTrack`, and `mediaType` are read on
    // the main thread once the item is ready to play.
    unsafe {
        let Some(video_type) = AVMediaTypeVideo else {
            return false;
        };
        item.tracks().iter().any(|track| {
            track.isEnabled()
                && track
                    .assetTrack()
                    .is_some_and(|asset_track| asset_track.isEnabled() && &*asset_track.mediaType() == video_type)
        })
    }
}

/// An output of IOSurface-backed, Metal-compatible NV12 frames.
fn video_output() -> Retained<AVPlayerItemVideoOutput> {
    // SAFETY: CoreVideo's constant keys, which are NSStrings too.
    let keys: [&NSString; 3] = unsafe {
        [
            cf_as_ns(kCVPixelBufferPixelFormatTypeKey),
            cf_as_ns(kCVPixelBufferIOSurfacePropertiesKey),
            cf_as_ns(kCVPixelBufferMetalCompatibilityKey),
        ]
    };
    let format = NSNumber::new_u32(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange);
    let surface = NSDictionary::<NSString, AnyObject>::new();
    let metal = NSNumber::new_bool(true);
    let values: [&AnyObject; 3] = [&format, &surface, &metal];
    let attributes = NSDictionary::from_slices(&keys, &values);
    // SAFETY: pixel buffer attributes of CoreVideo's keys and values.
    unsafe {
        AVPlayerItemVideoOutput::initWithPixelBufferAttributes(AVPlayerItemVideoOutput::alloc(), Some(&attributes))
    }
}

/// `string`, a CoreFoundation string, as the `NSString` it bridges to.
fn cf_as_ns(string: &CFString) -> &NSString {
    // SAFETY: CFString and NSString are toll-free bridged.
    unsafe { &*std::ptr::from_ref(string).cast::<NSString>() }
}

/// The time in seconds, if it's a number.
fn seconds(time: CMTime) -> Option<f64> {
    let valid = time.flags.contains(CMTimeFlags::Valid)
        && !time
            .flags
            .intersects(CMTimeFlags::PositiveInfinity | CMTimeFlags::NegativeInfinity | CMTimeFlags::Indefinite);
    if valid && time.timescale > 0 {
        // SAFETY: a plain conversion of a valid time.
        Some(unsafe { time.seconds() })
    } else {
        None
    }
}

/// The frame of `buffer`: the buffer itself, `gpu`, or its NV12 planes copied.
fn frame(buffer: Retained<CVPixelBuffer>, time: Option<f64>, gpu: bool) -> Result<VideoFrame, String> {
    let width = u32::try_from(CVPixelBufferGetWidth(&buffer)).map_err(|_| "pixel buffer width overflow")?;
    let height = u32::try_from(CVPixelBufferGetHeight(&buffer)).map_err(|_| "pixel buffer height overflow")?;
    if width == 0 || height == 0 {
        return Err(format!("empty pixel buffer ({width}x{height})"));
    }
    let size = Size::new(width, height);
    let format = CVPixelBufferGetPixelFormatType(&buffer);
    let range = if format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange {
        YuvRange::Full
    } else if format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange {
        YuvRange::Limited
    } else {
        return Err(format!("frames of pixel format {:?}", String::from_utf8_lossy(&format.to_be_bytes())));
    };
    let color = YuvColor { matrix: yuv_matrix(&buffer, height), range };
    let pixels = if gpu {
        // The frame owns the buffer's retain, which its drop releases.
        let buffer = std::ptr::NonNull::new(Retained::into_raw(buffer).cast()).ok_or("missing pixel buffer")?;
        // SAFETY: the player transfers its retain of the immutable pixel buffer.
        let buffer = unsafe { mln_gfx::video::NativeBuffer::from_raw(buffer) };
        VideoPixels::gpu(GpuFrame::CvPixelBuffer { buffer, color })
    } else {
        let locked = Locked::new(&buffer)?;
        let w = width as usize;
        let h = height as usize;
        let y = locked.plane(0, w, h)?;
        let uv = locked.plane(1, w.div_ceil(2) * 2, h.div_ceil(2))?;
        VideoPixels::Nv12 { y, uv, color }
    };
    Ok(VideoFrame { size, pixels, time })
}

/// The matrix that `buffer`'s attachment names, defaulting by height.
fn yuv_matrix(buffer: &CVPixelBuffer, height: u32) -> YuvMatrix {
    // SAFETY: `buffer` is immutable here, `kCVImageBufferYCbCrMatrixKey` is a
    // CoreVideo constant string, and no mode pointer is passed.
    #[expect(deprecated, reason = "CVBufferGetAttachment supports older Apple deployment targets")]
    let value = unsafe { buffer.get_attachment(kCVImageBufferYCbCrMatrixKey, std::ptr::null_mut()) };
    let Some(name) = value.as_deref().and_then(|value| value.downcast_ref::<CFString>()) else {
        return YuvColor::default_for_height(height).matrix;
    };
    // SAFETY: as above.
    let (bt601, bt2020) = unsafe { (kCVImageBufferYCbCrMatrix_ITU_R_601_4, kCVImageBufferYCbCrMatrix_ITU_R_2020) };
    if name == bt601 {
        YuvMatrix::Bt601
    } else if name == bt2020 {
        YuvMatrix::Bt2020
    } else {
        YuvMatrix::Bt709
    }
}

/// A pixel buffer locked for reading, which unlocks as it drops.
struct Locked<'a>(&'a CVPixelBuffer);

impl<'a> Locked<'a> {
    fn new(buffer: &'a CVPixelBuffer) -> Result<Locked<'a>, String> {
        // SAFETY: a valid buffer, which the drop unlocks.
        let status = unsafe { CVPixelBufferLockBaseAddress(buffer, CVPixelBufferLockFlags::ReadOnly) };
        if status == kCVReturnSuccess { Ok(Locked(buffer)) } else { Err(format!("locking a frame failed ({status})")) }
    }

    /// A tightly packed copy of plane `index`'s rows from a planar buffer.
    fn plane(&self, index: usize, row_bytes: usize, height: usize) -> Result<CpuPlane, String> {
        if !CVPixelBufferIsPlanar(self.0) || index >= CVPixelBufferGetPlaneCount(self.0) {
            return Err(format!("pixel buffer missing plane {index}"));
        }
        let stride = CVPixelBufferGetBytesPerRowOfPlane(self.0, index);
        let rows = CVPixelBufferGetHeightOfPlane(self.0, index);
        let base = CVPixelBufferGetBaseAddressOfPlane(self.0, index).cast::<u8>();
        copy_plane(base, stride, rows, row_bytes, height)
    }
}

/// Copies a locked plane's rows tightly after checking its pointer and bounds,
/// so the render thread uploads without a second strip-padding pass.
fn copy_plane(
    base: *const u8,
    stride: usize,
    rows: usize,
    row_bytes: usize,
    height: usize,
) -> Result<CpuPlane, String> {
    if base.is_null() {
        return Err("pixel buffer has a null base address".to_owned());
    }
    if stride == 0 || stride < row_bytes || rows < height {
        return Err(format!("pixel buffer plane too small ({stride}x{rows}, need at least {row_bytes}x{height})"));
    }
    let byte_len = stride.checked_mul(height).ok_or("pixel buffer plane byte size overflow")?;
    // SAFETY: the locked plane has at least `height` rows of `stride` bytes.
    let src = unsafe { std::slice::from_raw_parts(base, byte_len) };
    let data = if stride == row_bytes {
        src.to_vec()
    } else {
        let mut packed = Vec::with_capacity(row_bytes * height);
        for row in src.chunks_exact(stride) {
            packed.extend_from_slice(&row[..row_bytes]);
        }
        packed
    };
    Ok(CpuPlane { data, stride: row_bytes })
}

impl Drop for Locked<'_> {
    fn drop(&mut self) {
        // SAFETY: locked in `new` with the same flags.
        unsafe { CVPixelBufferUnlockBaseAddress(self.0, CVPixelBufferLockFlags::ReadOnly) };
    }
}

/// The extension of `url`'s path, lowercase.
fn extension(url: &str) -> &str {
    let path = url.split(['?', '#']).next().unwrap_or_default();
    let name = path.rsplit('/').next().unwrap_or_default();
    match name.rsplit_once('.') {
        Some((stem, extension)) if !stem.is_empty() && extension.chars().all(|c| c.is_ascii_alphanumeric()) => {
            extension
        }
        _ => "",
    }
}

/// The uniform type identifier of a video of `extension`, MPEG-4 when it's
/// none `AVFoundation` knows by name here.
fn content_type(extension: &str) -> &'static str {
    match extension.to_ascii_lowercase().as_str() {
        "mov" | "qt" => "com.apple.quicktime-movie",
        "m4v" => "com.apple.m4v-video",
        "3gp" | "3gpp" => "public.3gpp",
        "3g2" => "public.3gpp2",
        "webm" => "org.webmproject.webm",
        "ts" | "mts" | "m2ts" => "public.mpeg-2-transport-stream",
        _ => "public.mpeg-4",
    }
}

/// What the loader serves: the video's bytes and its type.
struct LoaderIvars {
    source: Arc<ByteSource>,
    content_type: &'static str,
}

define_class!(
    /// Serves an asset's loading requests from a [`ByteSource`], each in
    /// full, on the loader's serial queue.
    #[unsafe(super(NSObject))]
    #[name = "MlnRsVideoResourceLoader"]
    #[ivars = LoaderIvars]
    struct Loader;

    unsafe impl NSObjectProtocol for Loader {}

    unsafe impl AVAssetResourceLoaderDelegate for Loader {
        #[unsafe(method(resourceLoader:shouldWaitForLoadingOfRequestedResource:))]
        fn should_wait(&self, _loader: &AVAssetResourceLoader, request: &AVAssetResourceLoadingRequest) -> bool {
            super::callback(false, || {
                autoreleasepool(|_| {
                    let result = mln_engine::exec::panic::catch(|| self.serve(request)).unwrap_or_else(|message| {
                        tracing::error!(
                            target: crate::log_target::RENDER,
                            error = %message,
                            "A video player's callback panicked"
                        );
                        Err(format!("the video loader panicked: {message}"))
                    });
                    // SAFETY: `isCancelled` is a thread-safe read; skip
                    // completing cancelled requests so `finishLoading` never
                    // runs with unset content information.
                    if unsafe { request.isCancelled() } {
                        return;
                    }
                    match result {
                        // SAFETY: the request's own completion, once.
                        Ok(()) => unsafe { request.finishLoading() },
                        Err(message) => {
                            let error = loading_error(&message);
                            // SAFETY: as above.
                            unsafe { request.finishLoadingWithError(Some(&error)) };
                        }
                    }
                });
                true
            })
        }
    }
);

impl Loader {
    fn new(source: Arc<ByteSource>, content_type: &'static str) -> Retained<Loader> {
        let this = Loader::alloc().set_ivars(LoaderIvars { source, content_type });
        // SAFETY: NSObject's init.
        unsafe { msg_send![super(this), init] }
    }

    /// Answers `request`'s content information and data requests.
    fn serve(&self, request: &AVAssetResourceLoadingRequest) -> Result<(), String> {
        let LoaderIvars { source, content_type } = self.ivars();
        // SAFETY: property reads and writes of the request, on the queue
        // its loader calls the delegate on.
        unsafe {
            let resolve_size = || source.resolve_size(|| request.isCancelled()).map_err(|error| error.to_string());
            if let Some(info) = request.contentInformationRequest() {
                let uti = NSString::from_str(content_type);
                if info.respondsToSelector(objc2::sel!(allowedContentTypes))
                    && let Some(allowed) = info.allowedContentTypes()
                    && !allowed.is_empty()
                    && !allowed.iter().any(|kind| *kind == *uti)
                {
                    return Err(format!("AVFoundation does not accept content type {content_type}"));
                }
                let Some(size) = resolve_size()? else {
                    return Ok(());
                };
                info.setContentType(Some(&uti));
                info.setContentLength(i64::try_from(size).map_err(|_| "a video too large")?);
                info.setByteRangeAccessSupported(true);
            }
            let Some(data) = request.dataRequest() else {
                return Ok(());
            };
            let mut offset = u64::try_from(data.currentOffset()).unwrap_or(0);
            let end = if data.requestsAllDataToEndOfResource() {
                let Some(size) = resolve_size()? else {
                    return Ok(());
                };
                size
            } else {
                let requested = u64::try_from(data.requestedOffset()).unwrap_or(0);
                requested.saturating_add(u64::try_from(data.requestedLength()).unwrap_or(0))
            };
            let mut buffer = vec![0; RESPONSE_BYTES];
            while offset < end {
                if request.isCancelled() {
                    return Ok(());
                }
                let want = usize::try_from(end - offset).map_or(buffer.len(), |left| left.min(buffer.len()));
                let read = source.read_at(offset, &mut buffer[..want]).map_err(|error| error.to_string())?;
                if read == 0 {
                    break;
                }
                data.respondWithData(&NSData::with_bytes(&buffer[..read]));
                offset += read as u64;
            }
        }
        Ok(())
    }
}

/// An error of a loading request, which `AVFoundation` shows as the item's.
fn loading_error(message: &str) -> Retained<NSError> {
    let description = NSString::from_str(message);
    // SAFETY: Foundation's constant key.
    let key = unsafe { NSLocalizedDescriptionKey };
    let value: &AnyObject = &description;
    let info = NSDictionary::<NSString, AnyObject>::from_slices(&[key], &[value]);
    // SAFETY: an error of a domain, a code and a user info of strings.
    unsafe { NSError::errorWithDomain_code_userInfo(ns_string!("MlnRsVideo"), -1, Some(&info)) }
}

#[cfg(test)]
mod tests {
    use std::ptr::NonNull;

    use objc2_core_video::CVPixelBufferCreate;

    use super::*;

    fn create_pixel_buffer(width: usize, height: usize, format: u32) -> Retained<CVPixelBuffer> {
        let mut raw: *mut CVPixelBuffer = std::ptr::null_mut();
        // SAFETY: out pointer is valid; null allocator/attributes use CoreVideo defaults.
        let status = unsafe { CVPixelBufferCreate(None, width, height, format, None, NonNull::from(&mut raw)) };
        assert_eq!(kCVReturnSuccess, status);
        // SAFETY: CVPixelBufferCreate returns an owned +1 reference.
        unsafe { Retained::from_raw(raw) }.expect("non-null pixel buffer")
    }

    #[test]
    fn planar_nv12_cpu_fallback_reads_luma_and_chroma_planes() {
        let buffer = create_pixel_buffer(4, 2, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange);
        assert!(CVPixelBufferIsPlanar(&buffer));
        assert_eq!(2, CVPixelBufferGetPlaneCount(&buffer));

        // SAFETY: valid buffer unlocked below.
        assert_eq!(kCVReturnSuccess, unsafe { CVPixelBufferLockBaseAddress(&buffer, CVPixelBufferLockFlags::empty()) });
        let y_stride = CVPixelBufferGetBytesPerRowOfPlane(&buffer, 0);
        let y_base = CVPixelBufferGetBaseAddressOfPlane(&buffer, 0).cast::<u8>();
        for row in 0..2 {
            // SAFETY: within locked Y plane bounds.
            let dst = unsafe { std::slice::from_raw_parts_mut(y_base.add(row * y_stride), 4) };
            dst.copy_from_slice(&[10 + row as u8, 20, 30, 40]);
        }
        let uv_stride = CVPixelBufferGetBytesPerRowOfPlane(&buffer, 1);
        assert!(uv_stride >= 4);
        let uv_base = CVPixelBufferGetBaseAddressOfPlane(&buffer, 1).cast::<u8>();
        // SAFETY: within locked UV plane bounds (1 row of 4 bytes).
        let uv_dst = unsafe { std::slice::from_raw_parts_mut(uv_base, 4) };
        uv_dst.copy_from_slice(&[100, 150, 200, 250]);
        // SAFETY: locked above with matching flags.
        unsafe { CVPixelBufferUnlockBaseAddress(&buffer, CVPixelBufferLockFlags::empty()) };

        let decoded = frame(buffer, Some(0.5), false).expect("planar NV12 CPU frame");
        assert_eq!(Size::new(4, 2), decoded.size);
        let VideoPixels::Nv12 { y, uv, color } = decoded.pixels else {
            panic!("expected CPU NV12 frame, got {:?}", decoded.pixels);
        };
        assert_eq!(YuvRange::Full, color.range);
        assert_eq!(4, y.stride);
        assert_eq!(4, uv.stride);
        assert_eq!(&[10, 20, 30, 40, 11, 20, 30, 40], &y.data[..]);
        assert_eq!(&[100, 150, 200, 250], &uv.data[..]);
    }

    #[test]
    fn copy_plane_rejects_null_or_short_planes_without_panicking() {
        let pixel = 0u8;
        assert!(copy_plane(std::ptr::null(), 16, 2, 16, 2).is_err());
        assert!(copy_plane(&raw const pixel, 0, 2, 4, 2).is_err());
        assert!(copy_plane(&raw const pixel, 2, 2, 4, 2).is_err());
        assert!(copy_plane(&raw const pixel, 4, 1, 4, 2).is_err());
    }
}
