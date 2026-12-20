//! Video sources: frames that a player hands the map, of each layout a
//! player sends from memory, drawn in place over the whole view.
//!
//! Each frame's four quarters are four colors, which must keep their colors
//! and their places on whichever backend the session renders.

#[cfg(all(target_os = "linux", not(target_env = "ohos")))]
mod linux;
#[cfg(any(target_os = "android", target_env = "ohos"))]
mod platform;

use std::sync::Arc;
use std::time::Duration;

#[cfg(any(all(target_os = "macos", feature = "metal"), windows))]
use mln_engine::video::GpuFrame;
use mln_engine::video::{
    CpuPlane, OpenRequest, VideoFrame, VideoPixels, VideoPlayer, VideoPlayers, YuvColor, YuvMatrix, YuvRange,
};
use mln_gfx::Size;
use mln_runtime::{MapOptions, VideoPlayback, VideoSourceUpdate};
use mln_style::bitmap::PremultipliedImage;
use mln_style::error::ErrorKind;
use parking_lot::Mutex;

use crate::support::{TestRuntime, map_with, offscreen, pixel, runtime, send, wait, wait_err};

struct StillMap {
    map: mln_runtime::Map,
    #[cfg_attr(
        not(any(all(target_os = "linux", not(target_env = "ohos")), target_os = "android")),
        expect(dead_code, reason = "keeps the test runtime alive")
    )]
    runtime: TestRuntime,
}

impl StillMap {
    fn new(players: Option<Arc<dyn VideoPlayers>>) -> Self {
        let size = mln_style::size::Size::new(512, 512);
        Self::on_target(players, offscreen(size))
    }

    #[cfg(all(target_os = "linux", not(target_env = "ohos")))]
    fn on_device(players: Option<Arc<dyn VideoPlayers>>, device: mln_runtime::Device) -> Self {
        let size = mln_style::size::Size::new(512, 512);
        Self::on_target(players, mln_runtime::RenderTarget::Offscreen { size, device: Some(device) })
    }

    fn on_target(players: Option<Arc<dyn VideoPlayers>>, target: mln_runtime::RenderTarget) -> Self {
        let runtime = runtime();
        let size = mln_style::size::Size::new(512, 512);
        let options = MapOptions {
            map: mln_engine::map::MapOptions {
                video_players: players,
                size,
                map_mode: mln_engine::map::MapMode::Static,
                ..Default::default()
            },
            ..Default::default()
        };
        let map = map_with(&runtime, options);
        wait(|r| map.attach_target(target, mln_runtime::AttachOptions::default(), r));
        Self { map, runtime }
    }

    fn load_json(&self, style: &str) {
        wait(|r| self.map.set_style_json(style, r));
    }

    fn try_render(&self) -> Result<PremultipliedImage, mln_runtime::Error> {
        send(|r| self.map.request_still_image(r))?;
        send(|r| self.map.read_texture(r))
    }

    fn render(&self) -> PremultipliedImage {
        self.try_render().unwrap()
    }
}

impl Drop for StillMap {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            wait(|r| self.map.dispose(r));
        }
    }
}

#[cfg(target_os = "android")]
fn serve(
    runtime: &mln_runtime::Runtime,
    answer: impl Fn(&mln_engine::storage::Resource) -> mln_engine::storage::Response + Send + Sync + 'static,
) {
    wait(|r| {
        runtime.set_resource_provider(
            move |request: mln_runtime::ResourceRequest| {
                let response = answer(request.resource());
                let _ = request.respond(response);
            },
            r,
        )
    });
}

/// The quarters' colors: top left, top right, bottom left, bottom right. The
/// last saturates no channel, so a wrong YUV range or matrix shows in it.
const QUARTERS: [[u8; 3]; 4] = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [64, 128, 192]];

/// Full-range BT.601, as JPEG encodes YUV.
const FULL_BT601: YuvColor = YuvColor { matrix: YuvMatrix::Bt601, range: YuvRange::Full };

/// The color of the quarter that `(x, y)` of a `size` frame is in.
fn quarter(size: Size, x: u32, y: u32) -> [u8; 3] {
    let index = usize::from(x >= size.width / 2) + 2 * usize::from(y >= size.height / 2);
    QUARTERS[index]
}

/// Full-range BT.601 YUV of an RGB color.
fn yuv([r, g, b]: [u8; 3]) -> [u8; 3] {
    let (r, g, b) = (f64::from(r), f64::from(g), f64::from(b));
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let u = 128.0 + (b - y) / (2.0 * (1.0 - 0.114));
    let v = 128.0 + (r - y) / (2.0 * (1.0 - 0.299));
    [y, u, v].map(|value| value.round().clamp(0.0, 255.0) as u8)
}

fn rgba_frame(size: Size) -> VideoFrame {
    let mut data = Vec::new();
    for y in 0..size.height {
        for x in 0..size.width {
            data.extend(quarter(size, x, y));
            data.push(255);
        }
    }
    VideoFrame { size, pixels: VideoPixels::rgba(size, data), time: None }
}

/// The frame's planes: luma, then each chroma sample of the 2x2 block it
/// covers, with each row `padding` bytes longer than its samples.
fn yuv_planes(size: Size, padding: usize) -> (CpuPlane, CpuPlane, CpuPlane) {
    let (width, height) = (size.width as usize, size.height as usize);
    let (chroma_width, chroma_height) = (width.div_ceil(2), height.div_ceil(2));
    let luma_stride = width + padding;
    let chroma_stride = chroma_width + padding;
    let mut y = vec![0; luma_stride * height];
    let mut u = vec![0; chroma_stride * chroma_height];
    let mut v = vec![0; chroma_stride * chroma_height];
    for row in 0..height {
        for column in 0..width {
            y[row * luma_stride + column] = yuv(quarter(size, column as u32, row as u32))[0];
        }
    }
    for row in 0..chroma_height {
        for column in 0..chroma_width {
            let [_, cb, cr] = yuv(quarter(size, (column * 2) as u32, (row * 2) as u32));
            u[row * chroma_stride + column] = cb;
            v[row * chroma_stride + column] = cr;
        }
    }
    (
        CpuPlane { data: y, stride: luma_stride },
        CpuPlane { data: u, stride: chroma_stride },
        CpuPlane { data: v, stride: chroma_stride },
    )
}

fn i420_frame(size: Size) -> VideoFrame {
    let (y, u, v) = yuv_planes(size, 3);
    VideoFrame { size, pixels: VideoPixels::I420 { y, u, v, color: FULL_BT601 }, time: None }
}

fn nv12_frame(size: Size) -> VideoFrame {
    let (y, u, v) = yuv_planes(size, 0);
    let stride = u.stride * 2 + 2;
    let rows = u.data.len() / u.stride;
    let mut uv = vec![0; stride * rows];
    for row in 0..rows {
        for x in 0..u.stride {
            uv[row * stride + x * 2] = u.data[row * u.stride + x];
            uv[row * stride + x * 2 + 1] = v.data[row * v.stride + x];
        }
    }
    VideoFrame {
        size,
        pixels: VideoPixels::Nv12 { y, uv: CpuPlane { data: uv, stride }, color: FULL_BT601 },
        time: None,
    }
}

fn ll(lat: f64, lon: f64) -> mln_style::geo::LatLng {
    mln_style::geo::LatLng::new(lat, lon).unwrap()
}

/// What a test's player was told.
#[derive(Debug, PartialEq)]
enum Call {
    Opened(Vec<String>),
    Played,
    Paused,
    Seeked(Duration),
    Dropped,
}

/// Opens players that hand each video the next of `frames`, at once, and
/// record what the map tells them in `calls`.
#[derive(Debug, Default)]
struct Players {
    frames: Mutex<Vec<VideoFrame>>,
    sink: Mutex<Option<mln_engine::video::FrameSink>>,
    calls: Arc<Mutex<Vec<Call>>>,
}

impl Players {
    fn of(frames: Vec<VideoFrame>) -> Arc<Players> {
        Arc::new(Players { frames: Mutex::new(frames), ..Self::default() })
    }

    fn calls(&self) -> Vec<Call> {
        std::mem::take(&mut *self.calls.lock())
    }
}

struct Player(Arc<Mutex<Vec<Call>>>);

impl VideoPlayer for Player {
    fn play(&mut self) {
        self.0.lock().push(Call::Played);
    }

    fn pause(&mut self) {
        self.0.lock().push(Call::Paused);
    }

    fn seek(&mut self, position: Duration) {
        self.0.lock().push(Call::Seeked(position));
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        self.0.lock().push(Call::Dropped);
    }
}

impl VideoPlayers for Players {
    fn open(&self, request: OpenRequest) -> Result<Box<dyn VideoPlayer>, String> {
        self.calls.lock().push(Call::Opened(request.urls));
        let mut frames = self.frames.lock();
        if frames.is_empty() {
            return Err("no frames left".to_owned());
        }
        request.frames.push(frames.remove(0));
        *self.sink.lock() = Some(request.frames);
        Ok(Box::new(Player(Arc::clone(&self.calls))))
    }
}

/// A style whose video, of `urls`, covers the whole view at zoom 0.
fn video_style(urls: &str) -> String {
    format!(
        r#"{{
          "version": 8,
          "center": [0, 0],
          "zoom": 0,
          "sources": {{
            "video": {{
              "type": "video",
              "urls": {urls},
              "coordinates": [[-180, 85], [180, 85], [180, -85], [-180, -85]]
            }}
          }},
          "layers": [{{"id": "video", "type": "raster", "source": "video", "paint": {{"raster-fade-duration": 0}}}}]
        }}"#
    )
}

/// A still map whose video `players` play, at zoom 0, where the world and
/// the video fill the view.
fn video_map(players: Arc<dyn VideoPlayers>) -> StillMap {
    let map = StillMap::new(Some(players));
    map.load_json(&video_style(r#"["fixture://video.mp4", "fixture://video.webm"]"#));
    map
}

#[cfg(all(target_os = "linux", not(target_env = "ohos")))]
fn video_map_on_device(players: Arc<dyn VideoPlayers>, device: mln_runtime::Device) -> StillMap {
    let map = StillMap::on_device(Some(players), device);
    map.load_json(&video_style(r#"["fixture://video.mp4", "fixture://video.webm"]"#));
    map
}

/// The colors at the center of each quarter of `image`, in the order of
/// [`QUARTERS`].
fn quarter_colors(image: &PremultipliedImage) -> [[u8; 4]; 4] {
    let size = image.size;
    [(1, 1), (3, 1), (1, 3), (3, 3)].map(|(x, y)| pixel(image, size.width * x / 4, size.height * y / 4))
}

/// Asserts that each quarter of `image` is opaque and, in each channel,
/// within 3 of its color.
#[track_caller]
fn assert_quarters(image: &PremultipliedImage, what: &str) {
    let colors = quarter_colors(image);
    let shows = colors
        .iter()
        .zip(QUARTERS)
        .all(|(actual, expected)| actual[3] == 255 && actual.iter().zip(expected).all(|(a, e)| a.abs_diff(e) <= 3));
    assert!(shows, "{what}: {colors:?}, expected {QUARTERS:?}");
}

#[test]
fn a_frame_of_each_layout_draws_in_place() {
    let cases = [
        ("RGBA", rgba_frame(Size::new(16, 16))),
        ("I420", i420_frame(Size::new(16, 16))),
        ("NV12", nv12_frame(Size::new(16, 16))),
        ("NV12 of odd size", nv12_frame(Size::new(17, 15))),
    ];
    for (what, frame) in cases {
        let map = video_map(Players::of(vec![frame]));
        assert_quarters(&map.render(), what);
    }
}

#[test]
fn a_change_in_video_resolution_replaces_the_displayed_frame() {
    let size = Size::new(1, 1);
    let black = VideoFrame { size, pixels: VideoPixels::rgba(size, vec![0, 0, 0, 255]), time: None };
    let players = Players::of(vec![black]);
    let map = video_map(Arc::<Players>::clone(&players));
    assert_eq!(quarter_colors(&map.render()), [[0, 0, 0, 255]; 4]);
    players.sink.lock().as_ref().unwrap().push(nv12_frame(Size::new(32, 16)));
    assert_quarters(&map.render(), "resized NV12 frame");
    // A second frame of the same size reuses cached bindings cleanly.
    players.sink.lock().as_ref().unwrap().push(nv12_frame(Size::new(32, 16)));
    assert_quarters(&map.render(), "second NV12 frame of same size");
}

#[test]
fn a_player_plays_the_urls_until_its_source_goes() {
    let players = Players::of(vec![rgba_frame(Size::new(16, 16))]);
    let map = video_map(Arc::<Players>::clone(&players));
    map.render();
    let urls = vec!["fixture://video.mp4".to_owned(), "fixture://video.webm".to_owned()];
    assert_eq!(vec![Call::Opened(urls)], players.calls());

    // Pause + seek in one update pauses first so the sought frame stays paused.
    wait(|r| {
        map.map.update_video_source(
            "video",
            VideoSourceUpdate {
                playback: Some(VideoPlayback::Paused),
                position: Some(Duration::from_millis(1500)),
                ..Default::default()
            },
            r,
        )
    });
    wait(|r| {
        map.map.update_video_source(
            "video",
            VideoSourceUpdate { playback: Some(VideoPlayback::Playing), ..Default::default() },
            r,
        )
    });
    assert_eq!(vec![Call::Paused, Call::Seeked(Duration::from_millis(1500)), Call::Played], players.calls());

    // Moving the video keeps its player.
    let corners = [ll(85.0, -90.0), ll(85.0, 90.0), ll(-85.0, 90.0), ll(-85.0, -90.0)];
    wait(|r| {
        map.map.update_video_source("video", VideoSourceUpdate { coordinates: Some(corners), ..Default::default() }, r)
    });
    let json = wait(|r| map.map.style_source_json("video", r)).unwrap();
    let source: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(source["coordinates"][0], serde_json::json!([-90.0, 85.0]));
    map.render();
    assert_eq!(Vec::<Call>::new(), players.calls());

    wait(|r| map.map.remove_style_layer("video", r));
    wait(|r| map.map.remove_style_source("video", r));
    assert_eq!(vec![Call::Dropped], players.calls());
}

#[test]
fn steering_a_source_that_isnt_a_video_fails() {
    let map = video_map(Players::of(vec![rgba_frame(Size::new(16, 16))]));
    let corners = [ll(1.0, 0.0), ll(1.0, 1.0), ll(0.0, 1.0), ll(0.0, 0.0)];
    wait(|r| map.map.add_style_source_json("image", r#"{"type":"image","coordinates":[[0,1],[1,1],[1,0],[0,0]]}"#, r));
    let cases = [("missing", ErrorKind::NotFound), ("image", ErrorKind::InvalidArgument)];
    for (source, kind) in cases {
        assert_eq!(
            kind,
            wait_err(|r| map.map.update_video_source(
                source,
                VideoSourceUpdate { coordinates: Some(corners), playback: Some(VideoPlayback::Paused), position: None },
                r,
            ))
            .kind,
            "{source}"
        );
    }
}

#[test]
fn a_video_that_doesnt_play_fails_a_still_image() {
    let map = video_map(Players::of(Vec::new()));
    let moved = [ll(85.0, -90.0), ll(85.0, 90.0), ll(-85.0, 90.0), ll(-85.0, -90.0)];
    let error = wait_err(|r| {
        map.map.update_video_source(
            "video",
            VideoSourceUpdate { coordinates: Some(moved), playback: Some(VideoPlayback::Paused), position: None },
            r,
        )
    });
    assert_eq!(error.kind, ErrorKind::Failed);
    let json = wait(|r| map.map.style_source_json("video", r)).expect("video source JSON");
    let source: serde_json::Value = serde_json::from_str(&json).expect("valid source JSON");
    assert_eq!(source["coordinates"][0], serde_json::json!([-180.0, 85.0]));
    wait(|r| {
        map.map.update_video_source("video", VideoSourceUpdate { coordinates: Some(moved), ..Default::default() }, r)
    });
    let error = map.try_render().expect_err("a still image of a video that doesn't play");
    assert!(error.message.contains("no frames left"), "{error}");

    wait(|r| map.map.set_style_layer_property("video", "visibility", r#""none""#, r));
    map.render();
}

#[test]
fn a_failed_player_rejects_the_entire_update() {
    let moved = [ll(85.0, -90.0), ll(85.0, 90.0), ll(-85.0, 90.0), ll(-85.0, -90.0)];
    let players = Players::of(vec![rgba_frame(Size::new(16, 16))]);
    let map = video_map(Arc::<Players>::clone(&players));
    players.sink.lock().as_ref().unwrap().fail("async decode error");
    let error = wait_err(|r| {
        map.map.update_video_source(
            "video",
            VideoSourceUpdate {
                coordinates: Some(moved),
                playback: Some(VideoPlayback::Paused),
                position: Some(Duration::from_secs(1)),
            },
            r,
        )
    });
    assert_eq!(error.kind, ErrorKind::Failed);
    let json = wait(|r| map.map.style_source_json("video", r)).expect("video source JSON");
    let source: serde_json::Value = serde_json::from_str(&json).expect("valid source JSON");
    assert_eq!(source["coordinates"][0], serde_json::json!([-180.0, 85.0]));
}

#[test]
fn a_failure_during_seek_does_not_split_an_accepted_update() {
    #[derive(Debug)]
    struct FailOnSeek;
    struct Decoder(mln_engine::video::FrameSink);

    impl VideoPlayers for FailOnSeek {
        fn open(&self, request: OpenRequest) -> Result<Box<dyn VideoPlayer>, String> {
            Ok(Box::new(Decoder(request.frames)))
        }
    }

    impl VideoPlayer for Decoder {
        fn pause(&mut self) {}
        fn play(&mut self) {}
        fn seek(&mut self, _: Duration) {
            self.0.fail("decode failed");
        }
    }

    let map = video_map(Arc::new(FailOnSeek));
    let update = VideoSourceUpdate {
        coordinates: Some([ll(85.0, -90.0), ll(85.0, 90.0), ll(-85.0, 90.0), ll(-85.0, -90.0)]),
        playback: Some(VideoPlayback::Playing),
        position: Some(Duration::from_secs(2)),
    };
    wait(|r| map.map.update_video_source("video", update, r));
    let json = wait(|r| map.map.style_source_json("video", r)).unwrap();
    let source: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(source["coordinates"][0], serde_json::json!([-90.0, 85.0]));
    assert_eq!(wait_err(|r| map.map.update_video_source("video", update, r)).kind, ErrorKind::Failed);
    assert!(map.try_render().unwrap_err().message.contains("decode failed"));
}

#[test]
fn a_rejected_frame_fails_each_still_until_a_valid_frame_arrives() {
    let mut frame = rgba_frame(Size::new(16, 16));
    frame.size = Size::new(32, 16);
    let players = Players::of(vec![frame]);
    let map = video_map(Arc::<Players>::clone(&players));
    assert_eq!(map.try_render().unwrap_err().kind, ErrorKind::Failed);
    assert_eq!(map.try_render().unwrap_err().kind, ErrorKind::Failed);
    players.sink.lock().as_ref().unwrap().push(rgba_frame(Size::new(16, 16)));
    assert_quarters(&map.render(), "valid frame after a rejection");
}

#[test]
fn a_hidden_video_lets_a_still_finish() {
    let map = video_map(Players::of(vec![rgba_frame(Size::new(16, 16))]));
    wait(|r| map.map.set_style_layer_property("video", "visibility", r#""none""#, r));
    map.render();
    wait(|r| map.map.set_style_layer_property("video", "visibility", r#""visible""#, r));
    assert_quarters(&map.render(), "shown after it was hidden");
}

/// Hands each video a first GPU frame that no backend imports, and the
/// quarters in memory once the renderer refuses it, which may be before the
/// frame that refused it ends.
#[derive(Debug)]
struct RefusedFirst {
    imported_planes: bool,
}

impl VideoPlayers for RefusedFirst {
    fn open(&self, request: OpenRequest) -> Result<Box<dyn VideoPlayer>, String> {
        // No renderer recognizes this producer's texture type.
        struct OtherDevice;
        impl mln_gfx::gpu::GpuImageSource for OtherDevice {}
        let size = Size::new(16, 16);
        let pixels = if self.imported_planes {
            VideoPixels::gpu(OtherDevice)
        } else {
            let region = mln_gfx::gpu::TextureRegion { x: 0, y: 0, size };
            VideoPixels::Image(mln_engine::image::ImageFrame::texture(OtherDevice, region))
        };
        request.frames.push(VideoFrame { size, pixels, time: None });
        request.frames.on_gpu_frames_refused(move |sink| {
            std::thread::spawn(move || sink.push(rgba_frame(size)));
        });
        Ok(Box::new(Player(Arc::default())))
    }
}

#[test]
fn a_still_image_waits_for_the_frame_that_replaces_a_refused_one() {
    for (what, imported_planes) in [("host texture", false), ("imported planes", true)] {
        let map = video_map(Arc::new(RefusedFirst { imported_planes }));
        assert_quarters(&map.render(), what);
    }
}

/// Frames in IOSurface-backed `CVPixelBuffer`s, which the Metal backend
/// imports and the others refuse.
#[cfg(all(target_os = "macos", feature = "metal"))]
mod pixel_buffers {
    #![expect(unsafe_code, reason = "CoreVideo's C API")]

    use std::ptr::NonNull;

    use objc2_core_foundation::{CFBoolean, CFDictionary, CFString, CFType};
    use objc2_core_video::{
        CVAttachmentMode, CVPixelBuffer, CVPixelBufferCreate, CVPixelBufferGetBaseAddress,
        CVPixelBufferGetBaseAddressOfPlane, CVPixelBufferGetBytesPerRow, CVPixelBufferGetBytesPerRowOfPlane,
        CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress,
        kCVImageBufferYCbCrMatrix_ITU_R_601_4, kCVImageBufferYCbCrMatrixKey, kCVPixelBufferIOSurfacePropertiesKey,
        kCVPixelBufferMetalCompatibilityKey, kCVPixelFormatType_32BGRA, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
        kCVReturnSuccess,
    };

    use super::*;

    /// A retained IOSurface-backed, Metal-compatible pixel buffer of
    /// `format` and `size`, whose planes `fill` writes: each plane's index,
    /// bytes and stride.
    fn pixel_buffer(size: Size, format: u32, fill: &dyn Fn(usize, &mut [u8], usize)) -> NonNull<CVPixelBuffer> {
        let surface = CFDictionary::<CFString, CFType>::empty();
        // SAFETY: CoreVideo's constant keys.
        let keys = unsafe { [kCVPixelBufferIOSurfacePropertiesKey, kCVPixelBufferMetalCompatibilityKey] };
        let values: [&CFType; 2] = [surface.as_ref(), CFBoolean::new(true).as_ref()];
        let attributes = CFDictionary::<CFString, CFType>::from_slices(&keys, &values);
        let mut buffer: *mut CVPixelBuffer = std::ptr::null_mut();
        // SAFETY: the attributes map strings to CF objects, as CoreVideo
        // reads them, and the out pointer is valid.
        let status = unsafe {
            CVPixelBufferCreate(
                None,
                size.width as usize,
                size.height as usize,
                format,
                Some(attributes.as_opaque()),
                NonNull::from(&mut buffer),
            )
        };
        assert_eq!(kCVReturnSuccess, status, "CVPixelBufferCreate");
        let buffer = NonNull::new(buffer).expect("a pixel buffer");
        // SAFETY: CoreVideo made the buffer, which this holds a retain of.
        let pixels = unsafe { buffer.as_ref() };
        // SAFETY: the buffer is valid, and unlocks below.
        assert_eq!(kCVReturnSuccess, unsafe { CVPixelBufferLockBaseAddress(pixels, CVPixelBufferLockFlags(0)) });
        if format == kCVPixelFormatType_32BGRA {
            let stride = CVPixelBufferGetBytesPerRow(pixels);
            let rows = size.height as usize;
            let base = CVPixelBufferGetBaseAddress(pixels).cast::<u8>();
            assert!(!base.is_null(), "buffer has no base address");
            // SAFETY: the locked buffer has `rows` rows of `stride` bytes.
            fill(0, unsafe { std::slice::from_raw_parts_mut(base, stride * rows) }, stride);
        } else {
            for plane in 0..2 {
                let stride = CVPixelBufferGetBytesPerRowOfPlane(pixels, plane);
                let rows = if plane == 0 { size.height } else { size.height.div_ceil(2) } as usize;
                let base = CVPixelBufferGetBaseAddressOfPlane(pixels, plane).cast::<u8>();
                assert!(!base.is_null(), "plane {plane} has no address");
                // SAFETY: the locked plane has `rows` rows of `stride` bytes.
                fill(plane, unsafe { std::slice::from_raw_parts_mut(base, stride * rows) }, stride);
            }
        }
        // SAFETY: locked above.
        assert_eq!(kCVReturnSuccess, unsafe { CVPixelBufferUnlockBaseAddress(pixels, CVPixelBufferLockFlags(0)) });
        buffer
    }

    /// Full-range NV12 quarters, whose attachment names BT.601.
    fn nv12_buffer(size: Size) -> NonNull<CVPixelBuffer> {
        let buffer = pixel_buffer(size, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, &|plane, data, stride| {
            for (y, row) in data.chunks_mut(stride).enumerate() {
                let y = y as u32;
                if plane == 0 {
                    for x in 0..size.width {
                        row[x as usize] = yuv(quarter(size, x, y))[0];
                    }
                } else {
                    for x in 0..size.width.div_ceil(2) {
                        let [_, u, v] = yuv(quarter(size, x * 2, y * 2));
                        row[x as usize * 2] = u;
                        row[x as usize * 2 + 1] = v;
                    }
                }
            }
        });
        // SAFETY: CoreVideo's constant strings, on a valid buffer.
        unsafe {
            buffer.as_ref().set_attachment(
                kCVImageBufferYCbCrMatrixKey,
                kCVImageBufferYCbCrMatrix_ITU_R_601_4.as_ref(),
                CVAttachmentMode::ShouldPropagate,
            );
        }
        buffer
    }

    /// Premultiplied BGRA quarters, with the bottom-right quarter at half alpha
    /// to verify that packed-color import preserves sampled alpha.
    fn bgra_buffer(size: Size) -> NonNull<CVPixelBuffer> {
        pixel_buffer(size, kCVPixelFormatType_32BGRA, &|_, data, stride| {
            for (y, row) in data.chunks_mut(stride).enumerate() {
                let y = y as u32;
                for x in 0..size.width {
                    let [r, g, b] = quarter(size, x, y);
                    let px = if x >= size.width / 2 && y >= size.height / 2 {
                        let a = 128u32;
                        let premul = |c: u8| ((u32::from(c) * a + 127) / 255) as u8;
                        [premul(b), premul(g), premul(r), a as u8]
                    } else {
                        [b, g, r, 255]
                    };
                    row[x as usize * 4..x as usize * 4 + 4].copy_from_slice(&px);
                }
            }
        })
    }

    fn pixel_buffer_frame(size: Size, buffer: NonNull<CVPixelBuffer>) -> VideoFrame {
        let pixels = VideoPixels::gpu(GpuFrame::CvPixelBuffer {
            // SAFETY: transfers the reference acquired for this frame.
            buffer: unsafe { mln_gfx::video::NativeBuffer::from_raw(buffer.cast()) },
            // The import reads the range from the pixel format and the
            // matrix from the buffer's attachment.
            color: YuvColor::default(),
        });
        VideoFrame { size, pixels, time: None }
    }

    #[test]
    fn a_pixel_buffer_of_each_format_draws_in_place() {
        if !crate::support::backend_selected(mln_runtime::BackendType::Metal) {
            return;
        }
        let size = Size::new(16, 16);
        let nv12 = video_map(Players::of(vec![pixel_buffer_frame(size, nv12_buffer(size))]));
        assert_quarters(&nv12.render(), "NV12 CVPixelBuffer");

        // Render the translucent BGRA buffer over an opaque white background to
        // pin that packed-color import preserves sampled alpha.
        let bgra = StillMap::new(Some(Players::of(vec![pixel_buffer_frame(size, bgra_buffer(size))])));
        bgra.load_json(
            r#"{
              "version": 8,
              "center": [0, 0],
              "zoom": 0,
              "sources": {
                "video": {
                  "type": "video",
                  "urls": ["fixture://video.mp4"],
                  "coordinates": [[-180, 85], [180, 85], [180, -85], [-180, -85]]
                }
              },
              "layers": [
                {"id": "bg", "type": "background", "paint": {"background-color": "white"}},
                {"id": "video", "type": "raster", "source": "video", "paint": {"raster-fade-duration": 0}}
              ]
            }"#,
        );
        let colors = quarter_colors(&bgra.render());
        let expected = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            // Bottom-right [64, 128, 192] at alpha 128 premultiplied
            // ([32, 64, 96, 128]) blended over white ([255, 255, 255, 255]).
            [159, 191, 223, 255],
        ];
        let matches = colors
            .iter()
            .zip(expected)
            .all(|(actual, expected)| actual.iter().zip(expected).all(|(a, e)| a.abs_diff(e) <= 3));
        assert!(matches, "BGRA CVPixelBuffer: {colors:?}, expected {expected:?}");
    }
}

/// Frames in D3D11 textures that the frame shares through an NT handle, as
/// a Media Foundation player sends them, which the D3D12 backend imports and
/// the others refuse.
#[cfg(windows)]
mod d3d11 {
    #![expect(unsafe_code, reason = "the frames' textures are made through the windows crate's D3D11")]

    use std::os::windows::io::{FromRawHandle as _, OwnedHandle};
    use std::sync::atomic::{AtomicBool, Ordering};

    use mln_engine::video::PlaneLayout;
    use mln_runtime::BackendType;
    use windows::Win32::Foundation::{HMODULE, LUID};
    use windows::Win32::Graphics::Direct3D::{
        D3D_DRIVER_TYPE, D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_UNKNOWN, D3D_DRIVER_TYPE_WARP,
    };
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_BIND_SHADER_RESOURCE, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_QUERY_DESC, D3D11_QUERY_EVENT,
        D3D11_RESOURCE_MISC_SHARED, D3D11_RESOURCE_MISC_SHARED_NTHANDLE, D3D11_SDK_VERSION, D3D11_SUBRESOURCE_DATA,
        D3D11_TEXTURE2D_DESC, D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Query, ID3D11Texture2D,
    };
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_NV12, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
    };
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_SHARED_RESOURCE_READ, DXGI_SHARED_RESOURCE_WRITE, IDXGIAdapter, IDXGIFactory4,
        IDXGIResource1,
    };
    use windows::core::{BOOL, Interface as _};

    use super::*;

    fn try_create_d3d11_device(
        adapter: Option<&IDXGIAdapter>,
        driver: D3D_DRIVER_TYPE,
    ) -> windows::core::Result<(ID3D11Device, ID3D11DeviceContext)> {
        let (mut device, mut context) = (None, None);
        // SAFETY: the call fills the device and its context.
        unsafe {
            D3D11CreateDevice(
                adapter,
                driver,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&raw mut device),
                None,
                Some(&raw mut context),
            )?;
        }
        Ok((device.expect("a device"), context.expect("a context")))
    }

    /// A D3D11 device on the adapter matching the session's selected D3D12
    /// device (or hardware with WARP fallback when another backend is active).
    fn create_d3d11_device(session: &mln_runtime::Device) -> (ID3D11Device, ID3D11DeviceContext) {
        #[cfg(feature = "d3d12")]
        if let mln_runtime::Device::D3d12(d3d12) = session {
            if d3d12.is_software() {
                return try_create_d3d11_device(None, D3D_DRIVER_TYPE_WARP).expect("a WARP D3D11 device");
            }
            let [l0, l1, l2, l3, h0, h1, h2, h3] = d3d12.adapter_luid();
            let luid =
                LUID { LowPart: u32::from_le_bytes([l0, l1, l2, l3]), HighPart: i32::from_le_bytes([h0, h1, h2, h3]) };
            // SAFETY: plain DXGI factory query for the matching adapter.
            let adapter: Option<IDXGIAdapter> = unsafe {
                CreateDXGIFactory1::<IDXGIFactory4>().ok().and_then(|factory| factory.EnumAdapterByLuid(luid).ok())
            };
            if let Some(ref adapter) = adapter {
                return try_create_d3d11_device(Some(adapter), D3D_DRIVER_TYPE_UNKNOWN)
                    .expect("a D3D11 device on the D3D12 adapter");
            }
        }
        #[cfg(not(feature = "d3d12"))]
        let _ = session;
        try_create_d3d11_device(None, D3D_DRIVER_TYPE_HARDWARE)
            .or_else(|_| try_create_d3d11_device(None, D3D_DRIVER_TYPE_WARP))
            .expect("a D3D11 device")
    }

    /// A shared D3D11 texture of `format` and `size` that holds `data`,
    /// rows `pitch` bytes apart (NV12's chroma rows after its luma rows),
    /// and the NT handle that shares it.
    fn shared_texture(
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        format: DXGI_FORMAT,
        size: Size,
        data: &[u8],
        pitch: usize,
    ) -> OwnedHandle {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: size.width,
            Height: size.height,
            MipLevels: 1,
            ArraySize: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            MiscFlags: (D3D11_RESOURCE_MISC_SHARED.0 | D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0) as u32,
            ..Default::default()
        };
        let initial =
            D3D11_SUBRESOURCE_DATA { pSysMem: data.as_ptr().cast(), SysMemPitch: pitch as u32, ..Default::default() };
        let mut texture: Option<ID3D11Texture2D> = None;
        let query_desc = D3D11_QUERY_DESC { Query: D3D11_QUERY_EVENT, MiscFlags: 0 };
        let mut query: Option<ID3D11Query> = None;
        // SAFETY: the descriptions and data outlive the calls; the handle is
        // then this function's, and the frame's once it owns it.
        unsafe {
            device
                .CreateTexture2D(&raw const desc, Some(&raw const initial), Some(&raw mut texture))
                .expect("a texture");
            let resource: IDXGIResource1 = texture.expect("a texture").cast().expect("a DXGI resource");
            let handle = resource
                .CreateSharedHandle(None, (DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE).0, None)
                .expect("a shared handle");
            // Wait for the D3D11 device to finish uploading the initial data
            // before handing the shared handle to D3D12. `GetData` returns
            // `Ok(())` for both `S_FALSE` and `S_OK`, setting `done` to TRUE
            // only once the event query completes (`S_OK`).
            device.CreateQuery(&raw const query_desc, Some(&raw mut query)).expect("an event query");
            let query = query.expect("an event query");
            context.End(&query);
            context.Flush();
            let mut done = BOOL(0);
            while !done.as_bool() {
                context
                    .GetData(&query, Some((&raw mut done).cast()), size_of::<BOOL>() as u32, 0)
                    .expect("D3D11 event query GetData");
                if !done.as_bool() {
                    std::thread::yield_now();
                }
            }
            OwnedHandle::from_raw_handle(handle.0)
        }
    }

    fn nv12_texture(device: &ID3D11Device, context: &ID3D11DeviceContext, size: Size) -> OwnedHandle {
        let (y, u, v) = yuv_planes(size, 0);
        let mut data = y.data;
        data.extend(u.data.into_iter().zip(v.data).flat_map(<[u8; 2]>::from));
        shared_texture(device, context, DXGI_FORMAT_NV12, size, &data, size.width as usize)
    }

    fn packed_texture(
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        size: Size,
        format: DXGI_FORMAT,
        bgra: bool,
    ) -> OwnedHandle {
        let mut data = Vec::with_capacity(size.width as usize * size.height as usize * 4);
        for y in 0..size.height {
            for x in 0..size.width {
                let [r, g, b] = quarter(size, x, y);
                data.extend(if bgra { [b, g, r, 255] } else { [r, g, b, 255] });
            }
        }
        shared_texture(device, context, format, size, &data, size.width as usize * 4)
    }

    /// Hands one GPU frame, recording whether a renderer refused it and
    /// answering a refusal with the same picture in memory.
    #[derive(Debug)]
    struct OneGpuFrame {
        frame: Mutex<Option<VideoFrame>>,
        refused: Arc<AtomicBool>,
    }

    impl VideoPlayers for OneGpuFrame {
        fn open(&self, request: OpenRequest) -> Result<Box<dyn VideoPlayer>, String> {
            let frame = self.frame.lock().take().ok_or("one video only")?;
            let in_memory = rgba_frame(frame.size);
            request.frames.push(frame);
            let refused = Arc::clone(&self.refused);
            request.frames.on_gpu_frames_refused(move |sink| {
                refused.store(true, Ordering::Relaxed);
                sink.push(in_memory);
            });
            Ok(Box::new(Player(Arc::default())))
        }
    }

    #[test]
    fn a_shared_texture_of_each_format_draws_in_place() {
        let session = crate::support::test_device()
            .unwrap_or_else(|| mln_runtime::Device::new(mln_runtime::DeviceOptions::default()).expect("a device"));
        let imports = session.backend() == BackendType::D3D12;
        let (device, context) = create_d3d11_device(&session);
        drop(session);

        let size = Size::new(16, 16);
        let cases = [
            ("shared NV12", nv12_texture(&device, &context, size), PlaneLayout::Nv12, FULL_BT601),
            (
                "shared BGRA",
                packed_texture(&device, &context, size, DXGI_FORMAT_B8G8R8A8_UNORM, true),
                PlaneLayout::Rgba,
                YuvColor::default(),
            ),
            (
                "shared RGBA",
                packed_texture(&device, &context, size, DXGI_FORMAT_R8G8B8A8_UNORM, false),
                PlaneLayout::Rgba,
                YuvColor::default(),
            ),
        ];
        for (what, handle, layout, color) in cases {
            let pixels = VideoPixels::gpu(GpuFrame::DxgiSharedHandle { handle, layout, color });
            let frame = VideoFrame { size, pixels, time: None };
            let players = Arc::new(OneGpuFrame { frame: Mutex::new(Some(frame)), refused: Arc::default() });
            let map = video_map(Arc::<OneGpuFrame>::clone(&players));
            let image = map.render();
            assert_eq!(!imports, players.refused.load(Ordering::Relaxed), "{what}: whether the backend refused");
            assert_quarters(&image, what);
        }
    }
}
