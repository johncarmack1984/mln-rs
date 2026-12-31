//! The platform's own frames for the GPU, drawn in place by the backend the
//! session renders with, or refused by one that doesn't import them; and the
//! platform's player drawing a video through the map.

#[cfg(target_os = "android")]
mod android;
#[cfg(target_env = "ohos")]
mod ohos;

use std::sync::{Arc, mpsc};

use mln_engine::storage::response::Reason;
use mln_engine::storage::{ResourceError, Response};
use mln_engine::video::{FrameSink, OpenRequest, VideoFrame, VideoPlayer, VideoPlayers};
use mln_style::bitmap::PremultipliedImage;
use parking_lot::Mutex;

use super::{Player, QUARTERS, StillMap, quarter_colors, rgba_frame, serve, video_map, video_style};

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

/// A second of 192x144 H.264 at 30 frames a second, BT.601 limited range,
/// whose quarters are red, green, blue and white for its first half and
/// their opposites for its second, which Android's and `OpenHarmony`'s
/// decoders play.
const VIDEO: &str = "video/quarters-android.mp4";
const FIRST_HALF: [[u8; 3]; 4] = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]];
const SECOND_HALF: [[u8; 3]; 4] = [[0, 255, 255], [255, 0, 255], [255, 255, 0], [0, 0, 0]];

/// Whether this system's `OH_AVSource` cannot load its own `DataStreamSource`
/// plugin. On the `OpenHarmony` 6.1 `x86_64` emulator image,
/// `libmedia_foundation.z.so` was compiled with `HST_PLUGIN_PATH` set to the
/// 32-bit path `/system/lib/media/media_plugins` even though the plugins live
/// in `/system/lib64/media/media_plugins`.
fn avsource_plugins_broken() -> bool {
    #[cfg(all(target_env = "ohos", target_arch = "x86_64"))]
    {
        const BROKEN_DIR: &[u8] = b"/system/lib/media/media_plugins";
        let plugin = std::path::Path::new("/system/lib/media/media_plugins/libmedia_plugin_DataStreamSource.z.so");
        if plugin.exists() {
            return false;
        }
        std::fs::read("/system/lib64/platformsdk/libmedia_foundation.z.so")
            .is_ok_and(|bytes| bytes.windows(BROKEN_DIR.len()).any(|window| window == BROKEN_DIR))
    }
    #[cfg(not(all(target_env = "ohos", target_arch = "x86_64")))]
    {
        false
    }
}

#[test]
fn the_platform_player_draws_a_video() {
    if avsource_plugins_broken() {
        eprintln!(
            "OpenHarmony x86_64 emulator's libmedia_foundation.z.so looks for plugins in /system/lib/media/media_plugins"
        );
        return;
    }
    // The map's options play videos with the platform's players.
    let map = StillMap::new(None);
    let video = std::fs::read(
        std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("testdata").join(VIDEO),
    )
    .unwrap();
    serve(&map.runtime, move |resource| match resource.data_range {
        Some((first, last)) => Response {
            body: mln_engine::storage::ResponseBody::Data(Arc::new(
                video.iter().copied().skip(first as usize).take((last - first + 1) as usize).collect(),
            )),
            total_size: Some(video.len() as u64),
            ..Response::default()
        },
        None => Response {
            body: mln_engine::storage::ResponseBody::Error(Box::new(ResourceError::new(
                Reason::NotFound,
                "no such resource",
            ))),
            ..Response::default()
        },
    });
    map.load_json(&video_style(r#"["fixture://video.mp4"]"#));
    // A still image waits for a frame that the renderer draws: from memory
    // when it refuses the player's first frames.
    let image = map.render();
    assert!(
        shows_quarters(&image, FIRST_HALF, 24) || shows_quarters(&image, SECOND_HALF, 24),
        "the video didn't draw: {:?}",
        quarter_colors(&image)
    );
}

/// BT.601 limited-range YUV of an RGB color.
fn limited_bt601([r, g, b]: [u8; 3]) -> [u8; 3] {
    let (r, g, b) = (f64::from(r), f64::from(g), f64::from(b));
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let samples = [
        16.0 + 219.0 * y / 255.0,
        128.0 + 224.0 * (b - y) / (1.772 * 255.0),
        128.0 + 224.0 * (r - y) / (1.402 * 255.0),
    ];
    samples.map(|sample| sample.round().clamp(0.0, 255.0) as u8)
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
