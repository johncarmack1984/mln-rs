//! Android's player: the NDK's media API, loaded at run time.

#![expect(unsafe_code, reason = "the NDK's media API is the FFI here")]

mod ndk;

use std::sync::Arc;
use std::time::Duration;

use mln_engine::video::{
    ByteSource, GpuFrame, GpuImage, OpenRequest, VideoFrame, VideoPixels, VideoPlayer, VideoPlayers, YuvColor,
    YuvMatrix, YuvRange,
};
use mln_gfx::Size;

use self::ndk::{Codec, DataSource, Extractor, Format, Image, ImageReader, Ndk};
use super::codec_player::{self, CodecBackend, Dequeue, Mode, Yuv420Format, Yuv420Layout, copy_yuv_420};
use crate::log_target;

const FRAMES_IN_FLIGHT: usize = 3;
const IMAGE_WAIT: Duration = Duration::from_secs(1);

/// Android's players.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AndroidPlayers;

impl VideoPlayers for AndroidPlayers {
    fn open(&self, request: OpenRequest) -> Result<Box<dyn VideoPlayer>, String> {
        codec_player::spawn::<AndroidBackend>(request)
    }
}

struct ImageLease {
    // Dropped before the reader: deleting a reader takes back its images.
    _image: Image,
    _reader: Arc<ImageReader>,
}

// SAFETY: a shared lease does nothing; it is only moved and dropped.
unsafe impl Sync for ImageLease {}

struct Decoder {
    // Drop order: codec before reader, whose window it renders into.
    codec: Codec,
    reader: Option<Arc<ImageReader>>,
}

impl Decoder {
    fn new(ndk: &'static Ndk, format: &Format, width: i32, height: i32, mode: Mode) -> Result<Decoder, String> {
        let reader = (mode == Mode::Gpu)
            .then(|| ImageReader::new(ndk, width, height, (FRAMES_IN_FLIGHT + 2) as i32).map(Arc::new))
            .transpose()?;
        let codec = Codec::decoder(ndk, format, reader.as_deref().map(ImageReader::window))?;
        Ok(Decoder { codec, reader })
    }
}

#[derive(Clone, Copy)]
struct OutputLayout {
    stride: usize,
    slice_height: usize,
    left: usize,
    top: usize,
    size: Size,
    color_format: i32,
    color: YuvColor,
}

fn color_format(format: i32) -> Result<Yuv420Format, String> {
    match format {
        // COLOR_FormatYUV420SemiPlanar, PackedSemiPlanar, TI semi-planar.
        21 | 39 | 0x7F00_0100 => Ok(Yuv420Format::Nv12),
        // OMX_QCOM_COLOR_FormatYVU420SemiPlanar (interleaved Cr/Cb -> NV21).
        0x7FA3_0C00 => Ok(Yuv420Format::Nv21),
        // COLOR_FormatYUV420Planar, PackedPlanar.
        19 | 20 => Ok(Yuv420Format::I420),
        other => Err(format!("unsupported Android decoder output color format: {other:#x}")),
    }
}

struct AndroidBackend {
    // Drop order: codec before reader, extractor before data source.
    decoder: Option<Decoder>,
    extractor: Extractor,
    source: DataSource,
    ndk: &'static Ndk,
    format: Format,
    width: i32,
    height: i32,
    output_layout: Option<OutputLayout>,
    rotation: i32,
}

impl AndroidBackend {
    fn decoder(&self) -> Result<&Decoder, String> {
        self.decoder.as_ref().ok_or_else(|| "the video decoder was released".to_owned())
    }

    fn color(&self) -> YuvColor {
        self.output_layout
            .map_or_else(|| YuvColor::default_for_height(self.height.max(0) as u32), |layout| layout.color)
    }

    fn read_output_layout(&self) -> Option<OutputLayout> {
        let format = self.decoder.as_ref()?.codec.output_format()?;
        let pos = |key| format.int32(key).filter(|&v| v > 0).map(|v| v as usize);
        let width = pos("width").unwrap_or(self.width.max(0) as usize);
        let height = pos("height").unwrap_or(self.height.max(0) as usize);
        let stride = pos("stride").unwrap_or(width).max(width);
        let slice_height = pos("slice-height").unwrap_or(height).max(height);
        let crop = format.rect("crop").or_else(|| {
            Some((
                format.int32("crop-left")?,
                format.int32("crop-top")?,
                format.int32("crop-right")?,
                format.int32("crop-bottom")?,
            ))
        });
        let (left, top, crop_w, crop_h) = match crop {
            Some((l, t, r, b))
                if l >= 0 && t >= 0 && r >= l && b >= t && (r as usize) < width && (b as usize) < height =>
            {
                (l as usize, t as usize, (r - l + 1) as usize, (b - t + 1) as usize)
            }
            _ => (0, 0, width, height),
        };
        let default = YuvColor::default_for_height(height as u32);
        let matrix = match format.int32("color-standard") {
            Some(1) => YuvMatrix::Bt709,
            Some(2 | 4) => YuvMatrix::Bt601,
            Some(6) => YuvMatrix::Bt2020,
            _ => default.matrix,
        };
        let range = match format.int32("color-range") {
            Some(1) => YuvRange::Full,
            Some(2) => YuvRange::Limited,
            _ => default.range,
        };
        let size = Size::new(u32::try_from(crop_w).ok()?, u32::try_from(crop_h).ok()?);
        let color_format = format.int32("color-format").unwrap_or(0);
        Some(OutputLayout { stride, slice_height, left, top, size, color_format, color: YuvColor { matrix, range } })
    }
}

impl CodecBackend for AndroidBackend {
    type Context = &'static Ndk;
    type Buffer = (usize, i32);

    fn init() -> Result<&'static Ndk, String> {
        Ndk::get()
    }

    fn open(
        ndk: &'static Ndk,
        bytes: Arc<ByteSource>,
        _is_cancelled: &dyn Fn() -> bool,
        prefer_gpu: bool,
    ) -> Result<Self, String> {
        let source = DataSource::new(ndk, bytes)?;
        let extractor = Extractor::new(ndk, &source).map_err(|error| match source.take_error() {
            Some(read) => format!("{error}: {read}"),
            None => error,
        })?;
        let (format, width, height) = extractor.select_video_track()?;
        let rotation = format.int32("rotation-degrees").unwrap_or(0).rem_euclid(360);
        let decoder =
            codec_player::open_decoder(prefer_gpu, rotation, |mode| Decoder::new(ndk, &format, width, height, mode))?;
        Ok(Self {
            decoder: Some(decoder),
            extractor,
            source,
            ndk,
            format,
            width,
            height,
            output_layout: None,
            rotation,
        })
    }

    fn start_time_us(&self) -> Option<i64> {
        None
    }

    fn duration_us(&self) -> Option<i64> {
        self.format.duration_us()
    }

    fn mode(&self) -> Mode {
        if self.decoder.as_ref().is_some_and(|d| d.reader.is_some()) { Mode::Gpu } else { Mode::Cpu }
    }

    fn recreate_decoder(&mut self, mode: Mode) -> Result<(), String> {
        self.decoder = None;
        self.output_layout = None;
        self.decoder = Some(Decoder::new(self.ndk, &self.format, self.width, self.height, mode)?);
        Ok(())
    }

    fn seek_demuxer(&mut self, time_us: i64, origin_us: i64) -> Result<(), String> {
        self.extractor.seek_to(origin_us.saturating_add(time_us)).map_err(|error| match self.source.take_error() {
            Some(read) => format!("{error}: {read}"),
            None => error,
        })
    }

    fn flush_decoder(&mut self) -> Result<(), String> {
        self.decoder()?.codec.flush()
    }

    fn queue_input(&mut self) -> Result<Option<bool>, String> {
        self.decoder()?.codec.queue_input(&self.extractor, &self.source)
    }

    fn dequeue_output(&mut self, timeout: Duration) -> Result<Dequeue<Self::Buffer>, String> {
        self.decoder()?.codec.dequeue_output(timeout)
    }

    fn on_format_changed(&mut self) -> bool {
        let Some(layout) = self.read_output_layout() else { return false };
        self.output_layout = Some(layout);
        if self.mode() == Mode::Gpu && (layout.left != 0 || layout.top != 0) {
            tracing::info!(target: log_target::RENDER, crop_left = layout.left, crop_top = layout.top, "Video frame has nonzero crop origin; switching to CPU path");
            return true;
        }
        false
    }

    fn discard_output(&mut self, (index, _): Self::Buffer) -> Result<(), String> {
        self.decoder()?.codec.release_output(index, false)
    }

    fn publish_output(&mut self, (index, size): Self::Buffer, time_us: i64) -> Result<Option<VideoFrame>, String> {
        let time = Some(time_us as f64 / 1e6);
        let frame = if let Some(reader) = self.decoder()?.reader.as_ref().map(Arc::clone) {
            self.decoder()?.codec.release_output(index, true)?;
            let image = match reader.acquire_latest(IMAGE_WAIT) {
                Ok(Some(image)) => image,
                Ok(None) => {
                    tracing::warn!(target: log_target::RENDER, "A decoded video frame didn't reach the image reader; switching to CPU path");
                    return Ok(None);
                }
                Err(error) => {
                    tracing::info!(target: log_target::RENDER, error = %error, "Image reader acquisition failed; switching to CPU path");
                    return Ok(None);
                }
            };
            let Some((buffer, width, height)) = image.acquire_full_buffer()? else {
                return Ok(None);
            };
            let frame = GpuImage::new(GpuFrame::AndroidHardwareBuffer {
                // SAFETY: transfers the reference acquired for this frame.
                buffer: unsafe { mln_gfx::video::NativeBuffer::from_raw(buffer) },
                color: self.color(),
            })
            .with_owner(Arc::new(ImageLease { _image: image, _reader: reader }));
            VideoFrame { size: Size::new(width, height), pixels: VideoPixels::gpu(frame), time }
        } else {
            let l =
                self.output_layout.or_else(|| self.read_output_layout()).ok_or("the decoder has no output format")?;
            self.output_layout = Some(l);
            let yuv = Yuv420Layout {
                format: color_format(l.color_format)?,
                stride: l.stride,
                slice_height: l.slice_height,
                left: l.left,
                top: l.top,
                size: l.size,
                color: l.color,
                rotation: self.rotation,
            };
            let codec = &self.decoder()?.codec;
            let pixels = codec.read_output_buffer(index, size, |bytes| copy_yuv_420(bytes, &yuv));
            codec.release_output(index, false)?;
            VideoFrame { size: yuv.display_size(), pixels: pixels?, time }
        };
        Ok(Some(frame))
    }
}
