//! Video sources: frames that a player hands the map, of each layout a
//! player sends from memory, drawn in place over the whole view.
//!
//! Each frame's four quarters are four colors, which must keep their colors
//! and their places on whichever backend the session renders.

use std::sync::Arc;
use std::time::Duration;

use mln_engine::video::{
    CpuPlane, OpenRequest, VideoFrame, VideoPixels, VideoPlayer, VideoPlayers, YuvColor, YuvMatrix, YuvRange,
};
use mln_gfx::Size;
use mln_runtime::MapOptions;
use mln_style::bitmap::PremultipliedImage;
use parking_lot::Mutex;

use crate::support::{TestRuntime, map_with, offscreen, pixel, runtime, send, wait};

struct StillMap {
    map: mln_runtime::Map,
    #[expect(dead_code, reason = "keeps the test runtime alive")]
    runtime: TestRuntime,
}

impl StillMap {
    fn new(players: Option<Arc<dyn VideoPlayers>>) -> Self {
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
        wait(|r| map.attach_target(offscreen(size), mln_runtime::AttachOptions::default(), r));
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

/// Opens players that hand each video the next of `frames`, at once.
#[derive(Debug, Default)]
struct Players {
    frames: Mutex<Vec<VideoFrame>>,
    sink: Mutex<Option<mln_engine::video::FrameSink>>,
}

impl Players {
    fn of(frames: Vec<VideoFrame>) -> Arc<Players> {
        Arc::new(Players { frames: Mutex::new(frames), ..Self::default() })
    }
}

struct Player;

impl VideoPlayer for Player {
    fn play(&mut self) {}
    fn pause(&mut self) {}
    fn seek(&mut self, _position: Duration) {}
}

impl VideoPlayers for Players {
    fn open(&self, request: OpenRequest) -> Result<Box<dyn VideoPlayer>, String> {
        let mut frames = self.frames.lock();
        if frames.is_empty() {
            return Err("no frames left".to_owned());
        }
        request.frames.push(frames.remove(0));
        *self.sink.lock() = Some(request.frames);
        Ok(Box::new(Player))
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
