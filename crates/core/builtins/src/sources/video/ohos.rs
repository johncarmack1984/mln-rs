//! `OpenHarmony` video playback with the synchronous `AVCodec` API (level 20).

#![expect(unsafe_code, reason = "OpenHarmony's AVCodec API is the FFI here")]

mod ffi;

use std::sync::Arc;
use std::time::Duration;

use mln_engine::video::{
    ByteSource, GpuFrame, GpuImage, OpenRequest, VideoFrame, VideoPixels, VideoPlayer, VideoPlayers, YuvColor,
    YuvMatrix, YuvRange,
};
use mln_gfx::Size;

use self::ffi::{Acquired, AvSource, BufferAttr, Demuxer, Format, Key, Surface};
use super::codec_player::{self, CodecBackend, Dequeue, Mode, Yuv420Format, Yuv420Layout, copy_yuv_420};
use crate::log_target;

/// How long a rendered frame may take to reach the surface.
const SURFACE_WAIT: Duration = Duration::from_secs(1);

/// `OpenHarmony`'s players.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OhosPlayers;

impl VideoPlayers for OhosPlayers {
    fn open(&self, request: OpenRequest) -> Result<Box<dyn VideoPlayer>, String> {
        codec_player::spawn::<OhosBackend>(request)
    }
}

/// Where a decoder into memory puts a frame's samples, as its output format
/// says.
#[derive(Clone, Copy, Debug)]
struct Layout {
    pixel_format: i32,
    stride: usize,
    slice_height: usize,
    width: u32,
    height: u32,
    left: usize,
    top: usize,
}

impl Layout {
    fn of(format: Option<&Format>, track_width: i32, track_height: i32) -> Layout {
        let int = |key| format.and_then(|format| format.int(key)).filter(|value| *value > 0);
        let width = int(Key::PictureWidth).unwrap_or(track_width).max(1);
        let height = int(Key::PictureHeight).unwrap_or(track_height).max(1);
        let stride = int(Key::Stride).unwrap_or(width).max(width);
        let slice_height = int(Key::SliceHeight).unwrap_or(height).max(height);
        let edge = |key| format.and_then(|format| format.int(key)).unwrap_or(0).max(0) as usize;
        Layout {
            pixel_format: int(Key::PixelFormat).unwrap_or(ffi::PIXEL_FORMAT_NV12),
            stride: stride as usize,
            slice_height: slice_height as usize,
            width: width as u32,
            height: height as u32,
            left: edge(Key::CropLeft),
            top: edge(Key::CropTop),
        }
    }

    fn to_yuv420(self, color: YuvColor, rotation: i32) -> Result<Yuv420Layout, String> {
        let format = match self.pixel_format {
            ffi::PIXEL_FORMAT_NV12 => Yuv420Format::Nv12,
            ffi::PIXEL_FORMAT_NV21 => Yuv420Format::Nv21,
            ffi::PIXEL_FORMAT_I420 => Yuv420Format::I420,
            other => return Err(format!("the decoder decodes into pixel format {other}, which isn't 4:2:0 YUV")),
        };
        Ok(Yuv420Layout {
            format,
            stride: self.stride,
            slice_height: self.slice_height,
            left: self.left,
            top: self.top,
            size: Size::new(self.width, self.height),
            color,
            rotation,
        })
    }
}

/// A decoder that renders into a surface or decodes into memory.
struct Decoder {
    // Before the surface, whose window it renders into.
    codec: ffi::Decoder,
    surface: Option<Arc<Surface>>,
    layout: Layout,
}

impl Decoder {
    fn new(format: &Format, width: i32, height: i32, mode: Mode) -> Result<Decoder, String> {
        let (surface, codec) = match mode {
            Mode::Gpu => {
                // The decoder's own format, which hardware decoders render in,
                // or RGBA where the system allocates no YUV surface buffers.
                let attempt = |pixel_format| {
                    let (surface, window) = Surface::new(width, height)?;
                    let codec = ffi::Decoder::new(format, pixel_format, Some(window))?;
                    Ok::<_, String>((Some(surface), codec))
                };
                attempt(None).or_else(|error| {
                    attempt(Some(ffi::PIXEL_FORMAT_RGBA)).map_err(|rgba| format!("{error}; in RGBA: {rgba}"))
                })?
            }
            Mode::Cpu => {
                let nv12 = ffi::Decoder::new(format, Some(ffi::PIXEL_FORMAT_NV12), None);
                let codec = nv12.or_else(|_| ffi::Decoder::new(format, None, None))?;
                (None, codec)
            }
        };
        let layout = Layout::of(codec.output_format().as_ref(), width, height);
        Ok(Decoder { codec, surface, layout })
    }
}

struct OhosBackend {
    // Drop order: codec before surface, demuxer before source.
    decoder: Option<Decoder>,
    demuxer: Demuxer,
    source: AvSource,
    format: Format,
    width: i32,
    height: i32,
    start_time_us: Option<i64>,
    rotation: i32,
    color: YuvColor,
}

impl OhosBackend {
    fn decoder(&self) -> Result<&Decoder, String> {
        self.decoder.as_ref().ok_or_else(|| "the video decoder was released".to_owned())
    }

    fn explain(&self, error: String) -> String {
        match self.source.take_error() {
            Some(read) => format!("{error}: {read}"),
            None => error,
        }
    }
}

impl CodecBackend for OhosBackend {
    type Context = ();
    type Buffer = (u32, BufferAttr);

    fn init() -> Result<(), String> {
        Ok(())
    }

    fn open((): (), bytes: Arc<ByteSource>, is_cancelled: &dyn Fn() -> bool, prefer_gpu: bool) -> Result<Self, String> {
        let source = AvSource::new(bytes, is_cancelled)?;
        let (track, format) = source.video_track().ok_or_else(|| match source.take_error() {
            Some(error) => format!("reading the video failed: {error}"),
            None => "the file has no video track".to_owned(),
        })?;
        let width = format.int(Key::Width).ok_or("the video track has no width")?;
        let height = format.int(Key::Height).ok_or("the video track has no height")?;
        let rotation = format.int(Key::Rotation).unwrap_or(0).rem_euclid(360);
        let start_time_us = format.track_start_time_us().or_else(|| source.start_time_us());
        let demuxer = Demuxer::new(&source, track)?;
        let decoder =
            codec_player::open_decoder(prefer_gpu, rotation, |mode| Decoder::new(&format, width, height, mode))?;
        let color = color(Some(&format), YuvColor::default_for_height(height.max(0) as u32));
        Ok(Self { decoder: Some(decoder), demuxer, source, format, width, height, start_time_us, rotation, color })
    }

    fn start_time_us(&self) -> Option<i64> {
        self.start_time_us
    }

    fn duration_us(&self) -> Option<i64> {
        self.demuxer.duration_us
    }

    fn mode(&self) -> Mode {
        if self.decoder.as_ref().is_some_and(|d| d.surface.is_some()) { Mode::Gpu } else { Mode::Cpu }
    }

    fn recreate_decoder(&mut self, mode: Mode) -> Result<(), String> {
        // Release the current codec first; outstanding `SurfaceBuffer`s keep
        // any old surface alive via `Arc` without holding the codec.
        self.decoder = None;
        self.decoder = Some(Decoder::new(&self.format, self.width, self.height, mode)?);
        Ok(())
    }

    fn seek_demuxer(&mut self, time_us: i64, _origin_us: i64) -> Result<(), String> {
        self.demuxer.seek_to(time_us).map_err(|error| self.explain(error))
    }

    fn flush_decoder(&mut self) -> Result<(), String> {
        self.decoder()?.codec.flush()
    }

    fn queue_input(&mut self) -> Result<Option<bool>, String> {
        self.decoder()?.codec.queue_input(&self.demuxer).map_err(|error| self.explain(error))
    }

    fn dequeue_output(&mut self, timeout: Duration) -> Result<Dequeue<Self::Buffer>, String> {
        self.decoder()?.codec.dequeue_output(timeout)
    }

    fn on_format_changed(&mut self) -> bool {
        if let Some(decoder) = self.decoder.as_mut() {
            let format = decoder.codec.output_format();
            self.color = color(format.as_ref(), self.color);
            decoder.layout = Layout::of(format.as_ref(), self.width, self.height);
        }
        false
    }

    fn discard_output(&mut self, (index, _): Self::Buffer) -> Result<(), String> {
        self.decoder()?.codec.free_output(index)
    }

    fn publish_output(&mut self, (index, attr): Self::Buffer, time_us: i64) -> Result<Option<VideoFrame>, String> {
        let time = Some(time_us as f64 / 1e6);
        let decoder = self.decoder()?;
        let frame = if let Some(surface) = &decoder.surface {
            decoder.codec.render_output(index)?;
            let mut buffer = match Surface::acquire(surface, SURFACE_WAIT)? {
                Acquired::Buffer(buffer) => buffer,
                Acquired::TimedOut(reason) => {
                    tracing::warn!(target: log_target::RENDER, reason, "Switching video frames to CPU path");
                    return Ok(None);
                }
            };
            let layout = decoder.layout;
            let (width, height) = buffer.size()?;
            if (layout.left, layout.top, layout.width, layout.height) != (0, 0, width, height) {
                tracing::info!(
                    target: log_target::RENDER,
                    picture_width = layout.width,
                    picture_height = layout.height,
                    buffer_width = width,
                    buffer_height = height,
                    "Video frames go through memory: the picture is part of its buffer"
                );
                return Ok(None);
            }
            let native = buffer.reference_native_buffer()?;
            let frame = GpuImage::new(GpuFrame::OhosNativeBuffer {
                // SAFETY: transfers the reference acquired for this frame.
                buffer: unsafe { mln_gfx::video::NativeBuffer::from_raw(native.cast()) },
                color: self.color,
            })
            .with_owner(Arc::new(buffer));
            VideoFrame { size: Size::new(layout.width, layout.height), pixels: VideoPixels::gpu(frame), time }
        } else {
            let yuv = decoder.layout.to_yuv420(self.color, self.rotation)?;
            let copied = decoder.codec.output_bytes(index, attr).and_then(|bytes| copy_yuv_420(bytes, &yuv));
            decoder.codec.free_output(index)?;
            VideoFrame { size: yuv.display_size(), pixels: copied?, time }
        };
        Ok(Some(frame))
    }
}

/// The colors that `format` says, H.273's matrix coefficients and a full range
/// flag, or `fallback`'s where it doesn't.
fn color(format: Option<&Format>, fallback: YuvColor) -> YuvColor {
    let Some(format) = format else { return fallback };
    let matrix = match format.int(Key::MatrixCoefficients) {
        Some(1) => YuvMatrix::Bt709,
        Some(5 | 6) => YuvMatrix::Bt601,
        Some(9 | 10) => YuvMatrix::Bt2020,
        _ => fallback.matrix,
    };
    let range = match format.int(Key::RangeFlag) {
        Some(0) => YuvRange::Limited,
        Some(_) => YuvRange::Full,
        None => fallback.range,
    };
    YuvColor { matrix, range }
}
