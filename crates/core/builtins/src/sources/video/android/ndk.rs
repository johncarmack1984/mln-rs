//! Dynamic bindings and RAII owners for Android's NDK media (`libmediandk`)
//! and hardware buffer (`libnativewindow`) APIs.

use std::ffi::{CStr, CString, c_char, c_int, c_long, c_void};
use std::io;
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use libloading::Library;
use mln_engine::video::ByteSource;
use parking_lot::Mutex;

use crate::sources::video::codec_player::{CallbackSignal, DecodedOutput, Dequeue};

type Status = c_int;

const OK: Status = 0;
const NO_BUFFER_AVAILABLE: Status = -30001;
const MAX_IMAGES_ACQUIRED: Status = -30002;
const TRY_AGAIN_LATER: isize = -1;
const OUTPUT_FORMAT_CHANGED: isize = -2;
const OUTPUT_BUFFERS_CHANGED: isize = -3;
const END_OF_STREAM: u32 = 4;
const SEEK_PREVIOUS_SYNC: c_int = 0;
const YUV_420_888: i32 = 0x23;
const USAGE_GPU_SAMPLED_IMAGE: u64 = 1 << 8;

macro_rules! opaque {
    ($($name:ident),*) => { $(#[repr(C)] pub(super) struct $name { _private: [u8; 0] })* };
}

opaque!(AMediaDataSource, AMediaExtractor, AMediaFormat, AMediaCodec, AImageReader, AImage, ANativeWindow);

pub(super) type HardwareBuffer = c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct BufferInfo {
    _offset: i32,
    size: i32,
    presentation_time_us: i64,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CropRect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[repr(C)]
struct ImageListener {
    context: *mut c_void,
    on_image_available: unsafe extern "C" fn(*mut c_void, *mut AImageReader),
}

type ReadAt = unsafe extern "C" fn(*mut c_void, i64, *mut c_void, usize) -> isize;
type GetSize = unsafe extern "C" fn(*mut c_void) -> isize;
type Close = unsafe extern "C" fn(*mut c_void);

macro_rules! functions {
    ($table:ident from $library:literal { $($field:ident = $symbol:literal: fn($($arg:ty),*) $(-> $ret:ty)?;)* }) => {
        pub(super) struct $table {
            _library: Library,
            $($field: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)*
        }

        impl $table {
            fn load() -> Result<$table, String> {
                // SAFETY: system library with documented NDK symbol signatures.
                unsafe {
                    let library = Library::new($library).map_err(|error| format!("{}: {error}", $library))?;
                    $(
                        let $field = *library
                            .get::<unsafe extern "C" fn($($arg),*) $(-> $ret)?>(concat!($symbol, "\0").as_bytes())
                            .map_err(|error| format!("{}: {error}", $symbol))?;
                    )*
                    Ok($table { _library: library, $($field),* })
                }
            }
        }
    };
}

functions!(Media from "libmediandk.so" {
    data_source_new = "AMediaDataSource_new": fn() -> *mut AMediaDataSource;
    data_source_delete = "AMediaDataSource_delete": fn(*mut AMediaDataSource);
    data_source_set_userdata = "AMediaDataSource_setUserdata": fn(*mut AMediaDataSource, *mut c_void);
    data_source_set_read_at = "AMediaDataSource_setReadAt": fn(*mut AMediaDataSource, ReadAt);
    data_source_set_get_size = "AMediaDataSource_setGetSize": fn(*mut AMediaDataSource, GetSize);
    data_source_set_close = "AMediaDataSource_setClose": fn(*mut AMediaDataSource, Close);

    extractor_new = "AMediaExtractor_new": fn() -> *mut AMediaExtractor;
    extractor_delete = "AMediaExtractor_delete": fn(*mut AMediaExtractor) -> Status;
    extractor_set_data_source = "AMediaExtractor_setDataSourceCustom": fn(*mut AMediaExtractor, *mut AMediaDataSource) -> Status;
    extractor_track_count = "AMediaExtractor_getTrackCount": fn(*mut AMediaExtractor) -> usize;
    extractor_track_format = "AMediaExtractor_getTrackFormat": fn(*mut AMediaExtractor, usize) -> *mut AMediaFormat;
    extractor_select_track = "AMediaExtractor_selectTrack": fn(*mut AMediaExtractor, usize) -> Status;
    extractor_read_sample = "AMediaExtractor_readSampleData": fn(*mut AMediaExtractor, *mut u8, usize) -> isize;
    extractor_sample_time = "AMediaExtractor_getSampleTime": fn(*mut AMediaExtractor) -> i64;
    extractor_sample_track_index = "AMediaExtractor_getSampleTrackIndex": fn(*mut AMediaExtractor) -> c_int;
    extractor_advance = "AMediaExtractor_advance": fn(*mut AMediaExtractor) -> bool;
    extractor_seek_to = "AMediaExtractor_seekTo": fn(*mut AMediaExtractor, i64, c_int) -> Status;

    format_delete = "AMediaFormat_delete": fn(*mut AMediaFormat) -> Status;
    format_get_int64 = "AMediaFormat_getInt64": fn(*mut AMediaFormat, *const c_char, *mut i64) -> bool;
    format_get_int32 = "AMediaFormat_getInt32": fn(*mut AMediaFormat, *const c_char, *mut i32) -> bool;
    format_get_rect = "AMediaFormat_getRect": fn(*mut AMediaFormat, *const c_char, *mut i32, *mut i32, *mut i32, *mut i32) -> bool;
    format_get_string = "AMediaFormat_getString": fn(*mut AMediaFormat, *const c_char, *mut *const c_char) -> bool;

    codec_create_decoder = "AMediaCodec_createDecoderByType": fn(*const c_char) -> *mut AMediaCodec;
    codec_delete = "AMediaCodec_delete": fn(*mut AMediaCodec) -> Status;
    codec_configure = "AMediaCodec_configure": fn(*mut AMediaCodec, *const AMediaFormat, *mut ANativeWindow, *mut c_void, u32) -> Status;
    codec_start = "AMediaCodec_start": fn(*mut AMediaCodec) -> Status;
    codec_stop = "AMediaCodec_stop": fn(*mut AMediaCodec) -> Status;
    codec_flush = "AMediaCodec_flush": fn(*mut AMediaCodec) -> Status;
    codec_dequeue_input = "AMediaCodec_dequeueInputBuffer": fn(*mut AMediaCodec, i64) -> isize;
    codec_input_buffer = "AMediaCodec_getInputBuffer": fn(*mut AMediaCodec, usize, *mut usize) -> *mut u8;
    codec_queue_input = "AMediaCodec_queueInputBuffer": fn(*mut AMediaCodec, usize, c_long, usize, u64, u32) -> Status;
    codec_dequeue_output = "AMediaCodec_dequeueOutputBuffer": fn(*mut AMediaCodec, *mut BufferInfo, i64) -> isize;
    codec_output_buffer = "AMediaCodec_getOutputBuffer": fn(*mut AMediaCodec, usize, *mut usize) -> *mut u8;
    codec_output_format = "AMediaCodec_getOutputFormat": fn(*mut AMediaCodec) -> *mut AMediaFormat;
    codec_release_output = "AMediaCodec_releaseOutputBuffer": fn(*mut AMediaCodec, usize, bool) -> Status;

    reader_new = "AImageReader_newWithUsage": fn(i32, i32, i32, u64, i32, *mut *mut AImageReader) -> Status;
    reader_delete = "AImageReader_delete": fn(*mut AImageReader);
    reader_window = "AImageReader_getWindow": fn(*mut AImageReader, *mut *mut ANativeWindow) -> Status;
    reader_set_listener = "AImageReader_setImageListener": fn(*mut AImageReader, *mut ImageListener) -> Status;
    reader_acquire_latest = "AImageReader_acquireLatestImage": fn(*mut AImageReader, *mut *mut AImage) -> Status;

    image_delete = "AImage_delete": fn(*mut AImage);
    image_width = "AImage_getWidth": fn(*const AImage, *mut i32) -> Status;
    image_height = "AImage_getHeight": fn(*const AImage, *mut i32) -> Status;
    image_crop_rect = "AImage_getCropRect": fn(*const AImage, *mut CropRect) -> Status;
    image_hardware_buffer = "AImage_getHardwareBuffer": fn(*const AImage, *mut *mut HardwareBuffer) -> Status;
});

#[repr(C)]
#[derive(Default)]
struct HardwareBufferDesc {
    width: u32,
    height: u32,
    layers: u32,
    format: u32,
    usage: u64,
    stride: u32,
    rfu0: u32,
    rfu1: u64,
}

functions!(Window from "libnativewindow.so" {
    buffer_acquire = "AHardwareBuffer_acquire": fn(*mut HardwareBuffer);
    buffer_describe = "AHardwareBuffer_describe": fn(*const HardwareBuffer, *mut HardwareBufferDesc);
});

functions!(Binder from "libbinder_ndk.so" {
    start_thread_pool = "ABinderProcess_startThreadPool": fn();
});

pub(super) struct Ndk {
    media: Media,
    window: Window,
    _binder: Option<Binder>,
}

impl Ndk {
    /// Loads the NDK media symbols once and starts a binder thread pool for
    /// non-app processes (API level 29+) so media callbacks can be delivered.
    pub(super) fn get() -> Result<&'static Ndk, String> {
        static NDK: OnceLock<Result<Ndk, String>> = OnceLock::new();
        NDK.get_or_init(|| {
            let binder = Binder::load().ok();
            if let Some(binder) = &binder {
                // SAFETY: idempotent when a binder thread pool already runs.
                unsafe { (binder.start_thread_pool)() };
            }
            Ok(Ndk { media: Media::load()?, window: Window::load()?, _binder: binder })
        })
        .as_ref()
        .map_err(|error| format!("the NDK's media API isn't there (it needs API level 28): {error}"))
    }
}

fn check(status: Status, what: &str) -> Result<(), String> {
    if status == OK { Ok(()) } else { Err(format!("{what} failed: {status}")) }
}

struct Reader {
    bytes: Arc<ByteSource>,
    error: Mutex<Option<io::Error>>,
}

unsafe extern "C" fn read_at(userdata: *mut c_void, offset: i64, buffer: *mut c_void, size: usize) -> isize {
    crate::sources::video::callback(-1, || {
        // SAFETY: `userdata` is `DataSource::reader`, which outlives the data source.
        let reader = unsafe { &*userdata.cast::<Reader>() };
        if size == 0 {
            return 0;
        }
        if buffer.is_null() {
            return -1;
        }
        let Ok(offset) = u64::try_from(offset) else { return -1 };
        // SAFETY: the extractor supplies `size` writable bytes until this callback returns.
        let buf = unsafe { std::slice::from_raw_parts_mut(buffer.cast::<MaybeUninit<u8>>(), size) };
        match reader.bytes.begin_read().read_full_uninit(offset, buf) {
            Ok(count) => isize::try_from(count).unwrap_or(-1),
            Err(error) => {
                *reader.error.lock() = Some(error);
                -1
            }
        }
    })
}

unsafe extern "C" fn get_size(userdata: *mut c_void) -> isize {
    crate::sources::video::callback(-1, || {
        // SAFETY: `userdata` is `DataSource::reader`, which outlives the data source.
        let reader = unsafe { &*userdata.cast::<Reader>() };
        match reader.bytes.size() {
            Ok(size) => size.and_then(|size| isize::try_from(size).ok()).unwrap_or(-1),
            Err(error) => {
                *reader.error.lock() = Some(error);
                -1
            }
        }
    })
}

unsafe extern "C" fn close(userdata: *mut c_void) {
    crate::sources::video::callback((), || {
        // SAFETY: `userdata` is `DataSource::reader`, which outlives the data source.
        unsafe { &*userdata.cast::<Reader>() }.bytes.cancel();
    });
}

pub(super) struct DataSource {
    ndk: &'static Ndk,
    raw: NonNull<AMediaDataSource>,
    reader: Box<Reader>,
}

impl DataSource {
    pub(super) fn new(ndk: &'static Ndk, bytes: Arc<ByteSource>) -> Result<DataSource, String> {
        let media = &ndk.media;
        // SAFETY: no preconditions.
        let raw = NonNull::new(unsafe { (media.data_source_new)() }).ok_or("AMediaDataSource_new failed")?;
        let reader = Box::new(Reader { bytes, error: Mutex::new(None) });
        // SAFETY: `raw` is live and `reader` stays pinned in its `Box` for `DataSource`'s lifetime.
        unsafe {
            (media.data_source_set_userdata)(raw.as_ptr(), (&raw const *reader).cast_mut().cast());
            (media.data_source_set_read_at)(raw.as_ptr(), read_at);
            (media.data_source_set_get_size)(raw.as_ptr(), get_size);
            (media.data_source_set_close)(raw.as_ptr(), close);
        }
        Ok(DataSource { ndk, raw, reader })
    }

    pub(super) fn take_error(&self) -> Option<io::Error> {
        self.reader.error.lock().take()
    }
}

impl Drop for DataSource {
    fn drop(&mut self) {
        // SAFETY: owned `AMediaDataSource`; extractor drops before `DataSource`.
        unsafe { (self.ndk.media.data_source_delete)(self.raw.as_ptr()) };
    }
}

pub(super) struct Format {
    ndk: &'static Ndk,
    raw: NonNull<AMediaFormat>,
}

impl Format {
    pub(super) fn duration_us(&self) -> Option<i64> {
        let mut value = 0;
        // SAFETY: live track format and the NDK's AMEDIAFORMAT_KEY_DURATION.
        let known =
            unsafe { (self.ndk.media.format_get_int64)(self.raw.as_ptr(), c"durationUs".as_ptr(), &raw mut value) };
        (known && value > 0).then_some(value)
    }

    pub(super) fn int32(&self, key: &str) -> Option<i32> {
        let key = CString::new(key).ok()?;
        let mut value = 0;
        // SAFETY: live format and NUL-terminated key.
        unsafe { (self.ndk.media.format_get_int32)(self.raw.as_ptr(), key.as_ptr(), &raw mut value) }.then_some(value)
    }

    pub(super) fn rect(&self, key: &str) -> Option<(i32, i32, i32, i32)> {
        let key = CString::new(key).ok()?;
        let (mut l, mut t, mut r, mut b) = (0, 0, 0, 0);
        let f = self.ndk.media.format_get_rect;
        // SAFETY: live format and NUL-terminated key.
        unsafe { f(self.raw.as_ptr(), key.as_ptr(), &raw mut l, &raw mut t, &raw mut r, &raw mut b) }
            .then_some((l, t, r, b))
    }

    pub(super) fn string(&self, key: &str) -> Option<String> {
        let key = CString::new(key).ok()?;
        let mut value = std::ptr::null();
        // SAFETY: live format; returned C string is copied before `self` drops.
        unsafe {
            if !(self.ndk.media.format_get_string)(self.raw.as_ptr(), key.as_ptr(), &raw mut value) || value.is_null() {
                return None;
            }
            Some(CStr::from_ptr(value).to_string_lossy().into_owned())
        }
    }
}

impl Drop for Format {
    fn drop(&mut self) {
        // SAFETY: owned `AMediaFormat`.
        unsafe { (self.ndk.media.format_delete)(self.raw.as_ptr()) };
    }
}

pub(super) struct Extractor {
    ndk: &'static Ndk,
    raw: NonNull<AMediaExtractor>,
}

impl Extractor {
    pub(super) fn new(ndk: &'static Ndk, source: &DataSource) -> Result<Extractor, String> {
        let m = &ndk.media;
        // SAFETY: no preconditions.
        let raw = NonNull::new(unsafe { (m.extractor_new)() }).ok_or("AMediaExtractor_new failed")?;
        let extractor = Extractor { ndk, raw };
        // SAFETY: both objects are live and the caller keeps `source` alive past `extractor`.
        let status = unsafe { (m.extractor_set_data_source)(raw.as_ptr(), source.raw.as_ptr()) };
        check(status, "reading the video's container")?;
        Ok(extractor)
    }

    pub(super) fn select_video_track(&self) -> Result<(Format, i32, i32), String> {
        let m = &self.ndk.media;
        // SAFETY: live extractor.
        let count = unsafe { (m.extractor_track_count)(self.raw.as_ptr()) };
        for track in 0..count {
            // SAFETY: live extractor; returns an owned format.
            let Some(raw) = NonNull::new(unsafe { (m.extractor_track_format)(self.raw.as_ptr(), track) }) else {
                continue;
            };
            let format = Format { ndk: self.ndk, raw };
            if !format.string("mime").is_some_and(|mime| mime.starts_with("video/")) {
                continue;
            }
            // SAFETY: live extractor.
            check(unsafe { (m.extractor_select_track)(self.raw.as_ptr(), track) }, "selecting a track")?;
            let width = format.int32("width").ok_or("the video track has no width")?;
            let height = format.int32("height").ok_or("the video track has no height")?;
            return Ok((format, width, height));
        }
        Err("the file has no video track".to_owned())
    }

    pub(super) fn seek_to(&self, time_us: i64) -> Result<(), String> {
        // SAFETY: live extractor.
        check(unsafe { (self.ndk.media.extractor_seek_to)(self.raw.as_ptr(), time_us, SEEK_PREVIOUS_SYNC) }, "seeking")
    }
}

impl Drop for Extractor {
    fn drop(&mut self) {
        // SAFETY: owned `AMediaExtractor`.
        unsafe { (self.ndk.media.extractor_delete)(self.raw.as_ptr()) };
    }
}

pub(super) struct Codec {
    ndk: &'static Ndk,
    raw: NonNull<AMediaCodec>,
}

impl Codec {
    pub(super) fn decoder(
        ndk: &'static Ndk,
        format: &Format,
        window: Option<NonNull<ANativeWindow>>,
    ) -> Result<Codec, String> {
        let media = &ndk.media;
        let mime = format.string("mime").ok_or("the video track has no MIME type")?;
        let mime_c = CString::new(mime.clone()).map_err(|error| error.to_string())?;
        // SAFETY: valid C string.
        let raw = NonNull::new(unsafe { (media.codec_create_decoder)(mime_c.as_ptr()) })
            .ok_or_else(|| format!("no decoder of {mime}"))?;
        let codec = Codec { ndk, raw };
        let window_ptr = window.map_or(std::ptr::null_mut(), NonNull::as_ptr);
        // SAFETY: `raw` and `format` are live; caller keeps `window` alive while `codec` lives.
        let configured =
            unsafe { (media.codec_configure)(raw.as_ptr(), format.raw.as_ptr(), window_ptr, std::ptr::null_mut(), 0) };
        check(configured, &format!("configuring the {mime} decoder"))?;
        // SAFETY: `raw` is configured.
        check(unsafe { (media.codec_start)(raw.as_ptr()) }, &format!("starting the {mime} decoder"))?;
        Ok(codec)
    }

    pub(super) fn flush(&self) -> Result<(), String> {
        // SAFETY: live codec.
        check(unsafe { (self.ndk.media.codec_flush)(self.raw.as_ptr()) }, "flushing the decoder")
    }

    /// Queues `extractor`'s next sample into a free input buffer; returns
    /// `Ok(None)` when no buffer is free, or `Ok(Some(ended))` after queueing.
    pub(super) fn queue_input(&self, extractor: &Extractor, source: &DataSource) -> Result<Option<bool>, String> {
        let m = &self.ndk.media;
        // SAFETY: live codec.
        let Ok(index) = usize::try_from(unsafe { (m.codec_dequeue_input)(self.raw.as_ptr(), 0) }) else {
            return Ok(None);
        };
        let mut capacity = 0;
        // SAFETY: `index` is a dequeued input buffer owned until `queue_input`.
        let data = unsafe { (m.codec_input_buffer)(self.raw.as_ptr(), index, &raw mut capacity) };
        if data.is_null() {
            return Err("the decoder has no input buffer".to_owned());
        }
        // SAFETY: live extractor writing into `data` of `capacity` writable bytes.
        let read = unsafe { (m.extractor_read_sample)(extractor.raw.as_ptr(), data, capacity) };
        let (size, time_us, flags, ended) = if let Ok(size) = usize::try_from(read) {
            // SAFETY: live extractor.
            (size, unsafe { (m.extractor_sample_time)(extractor.raw.as_ptr()) }, 0, false)
        } else if let Some(error) = source.take_error() {
            return Err(format!("reading the video failed: {error}"));
        // SAFETY: live extractor.
        } else if unsafe { (m.extractor_sample_track_index)(extractor.raw.as_ptr()) } >= 0 {
            return Err(format!("video sample exceeds the {capacity}-byte decoder input buffer"));
        } else {
            (0, 0, END_OF_STREAM, true)
        };
        let time = u64::try_from(time_us).unwrap_or(0);
        // SAFETY: `index` is dequeued and `size` bytes were written.
        check(unsafe { (m.codec_queue_input)(self.raw.as_ptr(), index, 0, size, time, flags) }, "queueing a sample")?;
        if !ended {
            // SAFETY: live extractor.
            unsafe { (m.extractor_advance)(extractor.raw.as_ptr()) };
            if let Some(error) = source.take_error() {
                return Err(format!("reading the video failed: {error}"));
            }
        }
        Ok(Some(ended))
    }

    pub(super) fn dequeue_output(&self, timeout: Duration) -> Result<Dequeue<(usize, i32)>, String> {
        let mut info = BufferInfo::default();
        let timeout = i64::try_from(timeout.as_micros()).unwrap_or(i64::MAX);
        // SAFETY: live codec.
        match unsafe { (self.ndk.media.codec_dequeue_output)(self.raw.as_ptr(), &raw mut info, timeout) } {
            TRY_AGAIN_LATER | OUTPUT_BUFFERS_CHANGED => Ok(Dequeue::None),
            OUTPUT_FORMAT_CHANGED => Ok(Dequeue::FormatChanged),
            index => usize::try_from(index)
                .map(|index| {
                    Dequeue::Buffer(DecodedOutput {
                        handle: (index, info.size),
                        pts_us: info.presentation_time_us,
                        size: info.size,
                        eos: info.flags & END_OF_STREAM != 0,
                    })
                })
                .map_err(|_| format!("decoding failed: {index}")),
        }
    }

    pub(super) fn output_format(&self) -> Option<Format> {
        // SAFETY: live codec; returns an owned format.
        let raw = NonNull::new(unsafe { (self.ndk.media.codec_output_format)(self.raw.as_ptr()) })?;
        Some(Format { ndk: self.ndk, raw })
    }

    /// Reads `size` bytes directly from `AMediaCodec_getOutputBuffer`. NDK
    /// documents `out_size` and `BufferInfo::offset` as invalid through API 35
    /// because the returned pointer already addresses the valid output data.
    pub(super) fn read_output_buffer<T>(
        &self,
        index: usize,
        size: i32,
        read: impl FnOnce(&[u8]) -> Result<T, String>,
    ) -> Result<T, String> {
        let size = usize::try_from(size).map_err(|_| "negative output buffer size")?;
        // SAFETY: `index` is a dequeued output buffer; `out_size` is nullable per NDK docs.
        let data = unsafe { (self.ndk.media.codec_output_buffer)(self.raw.as_ptr(), index, std::ptr::null_mut()) };
        if data.is_null() {
            return Err("the decoder has no output buffer".to_owned());
        }
        // SAFETY: `data` points to `size` initialized bytes until `release_output`.
        read(unsafe { std::slice::from_raw_parts(data, size) })
    }

    pub(super) fn release_output(&self, index: usize, render: bool) -> Result<(), String> {
        // SAFETY: `index` is a dequeued output buffer.
        let status = unsafe { (self.ndk.media.codec_release_output)(self.raw.as_ptr(), index, render) };
        check(status, "releasing a decoded buffer")
    }
}

impl Drop for Codec {
    fn drop(&mut self) {
        // SAFETY: owned `AMediaCodec`.
        unsafe {
            (self.ndk.media.codec_stop)(self.raw.as_ptr());
            (self.ndk.media.codec_delete)(self.raw.as_ptr());
        }
    }
}

unsafe extern "C" fn on_image_available(context: *mut c_void, _reader: *mut AImageReader) {
    crate::sources::video::callback((), || CallbackSignal::notify(context));
}

pub(super) struct ImageReader {
    ndk: &'static Ndk,
    raw: NonNull<AImageReader>,
    window: NonNull<ANativeWindow>,
    signal: CallbackSignal,
}

// SAFETY: the reader is internally synchronized and can be released from any thread.
unsafe impl Send for ImageReader {}
// SAFETY: `AImageReader` locks internally and `CallbackSignal` is synchronized.
unsafe impl Sync for ImageReader {}

impl ImageReader {
    pub(super) fn new(ndk: &'static Ndk, width: i32, height: i32, max_images: i32) -> Result<ImageReader, String> {
        let media = &ndk.media;
        let mut raw = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        let status = unsafe {
            (media.reader_new)(width, height, YUV_420_888, USAGE_GPU_SAMPLED_IMAGE, max_images, &raw mut raw)
        };
        check(status, &format!("making a {width}x{height} image reader"))?;
        let raw = NonNull::new(raw).ok_or("AImageReader_newWithUsage made no reader")?;
        let mut reader = ImageReader { ndk, raw, window: NonNull::dangling(), signal: CallbackSignal::new() };
        let mut window = std::ptr::null_mut();
        // SAFETY: live reader; borrowed window lives with `reader`.
        check(unsafe { (media.reader_window)(raw.as_ptr(), &raw mut window) }, "getting the reader's window")?;
        reader.window = NonNull::new(window).ok_or("the image reader has no window")?;
        let mut listener = ImageListener { context: reader.signal.context(), on_image_available };
        // SAFETY: `listener.context` is an opaque ID resolved via `CallbackSignal`.
        check(unsafe { (media.reader_set_listener)(raw.as_ptr(), &raw mut listener) }, "listening for images")?;
        Ok(reader)
    }

    pub(super) fn window(&self) -> NonNull<ANativeWindow> {
        self.window
    }

    pub(super) fn acquire_latest(&self, timeout: Duration) -> Result<Option<Image>, String> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            self.signal.clear();
            let mut image = std::ptr::null_mut();
            // SAFETY: live reader.
            match unsafe { (self.ndk.media.reader_acquire_latest)(self.raw.as_ptr(), &raw mut image) } {
                OK => {
                    return NonNull::new(image)
                        .map(|raw| Some(Image { ndk: self.ndk, raw }))
                        .ok_or_else(|| "the image reader gave no image".to_owned());
                }
                NO_BUFFER_AVAILABLE if !self.signal.wait_until(deadline) => return Ok(None),
                NO_BUFFER_AVAILABLE => {}
                MAX_IMAGES_ACQUIRED if std::time::Instant::now() >= deadline => return Ok(None),
                MAX_IMAGES_ACQUIRED => std::thread::sleep(Duration::from_millis(2)),
                status => return Err(format!("acquiring an image failed: {status}")),
            }
        }
    }
}

impl Drop for ImageReader {
    fn drop(&mut self) {
        // SAFETY: sole owner of the reader. A racing callback only signals its ID.
        unsafe {
            (self.ndk.media.reader_set_listener)(self.raw.as_ptr(), std::ptr::null_mut());
            (self.ndk.media.reader_delete)(self.raw.as_ptr());
        }
    }
}

pub(super) struct Image {
    ndk: &'static Ndk,
    raw: NonNull<AImage>,
}

// SAFETY: the owner can release its acquired image on any thread.
unsafe impl Send for Image {}

impl Image {
    /// Returns an owned hardware buffer reference and its `(width, height)` if
    /// the image's size and crop rect cover the full buffer, or `Ok(None)` when
    /// the frame is cropped inside a larger buffer.
    pub(super) fn acquire_full_buffer(&self) -> Result<Option<(NonNull<HardwareBuffer>, u32, u32)>, String> {
        let m = &self.ndk.media;
        let (mut width, mut height) = (0, 0);
        let mut rect = CropRect::default();
        let mut raw_buf = std::ptr::null_mut();
        // SAFETY: live image; `raw_buf` is borrowed while `self` lives.
        unsafe {
            check((m.image_width)(self.raw.as_ptr(), &raw mut width), "AImage_getWidth")?;
            check((m.image_height)(self.raw.as_ptr(), &raw mut height), "AImage_getHeight")?;
            check((m.image_hardware_buffer)(self.raw.as_ptr(), &raw mut raw_buf), "AImage_getHardwareBuffer")?;
        }
        let buffer = NonNull::new(raw_buf).ok_or("the image has no hardware buffer")?;
        let (img_w, img_h) = (width.max(0) as u32, height.max(0) as u32);
        // SAFETY: live image.
        let crop_ok = unsafe { (m.image_crop_rect)(self.raw.as_ptr(), &raw mut rect) } == OK
            && rect.left >= 0
            && rect.top >= 0
            && rect.right > rect.left
            && rect.bottom > rect.top;
        let crop = if crop_ok {
            (rect.left as u32, rect.top as u32, rect.right as u32, rect.bottom as u32)
        } else {
            (0, 0, img_w, img_h)
        };
        let mut desc = HardwareBufferDesc::default();
        // SAFETY: borrowed buffer is live for this call.
        unsafe { (self.ndk.window.buffer_describe)(buffer.as_ptr(), &raw mut desc) };
        if crop != (0, 0, desc.width, desc.height) || (img_w, img_h) != (desc.width, desc.height) {
            tracing::info!(target: crate::log_target::RENDER, ?crop, buffer_width = desc.width, buffer_height = desc.height, "Video frame crop differs from hardware buffer bounds; switching to CPU path");
            return Ok(None);
        }
        // SAFETY: acquires one owned reference to the live buffer.
        unsafe { (self.ndk.window.buffer_acquire)(buffer.as_ptr()) };
        Ok(Some((buffer, desc.width, desc.height)))
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        // SAFETY: owned `AImage`.
        unsafe { (self.ndk.media.image_delete)(self.raw.as_ptr()) };
    }
}
