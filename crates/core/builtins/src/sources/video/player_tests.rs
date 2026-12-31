//! The platform's player on a device or an emulator, which plays
//! `testdata/video/quarters-android.mp4`: a second of 192x144 H.264 at 30
//! frames a second, BT.601 limited range, whose quarters are red, green, blue
//! and white for its first half and cyan, magenta, yellow and black for its
//! second. Some phones' hardware decoders refuse much smaller videos. It was
//! encoded from raw frames with `ffmpeg -f rawvideo -pix_fmt yuv420p
//! -s 192x144 -r 30 -color_range tv -colorspace smpte170m
//! -color_primaries smpte170m -color_trc smpte170m -i quarters.yuv
//! -c:v libx264 -profile:v baseline -g 10 -bsf:v filter_units=remove_types=6
//! -use_editlist 0 -movflags +faststart quarters-android.mp4`.

use std::sync::{Arc, mpsc};
use std::time::Duration;

use mln_engine::storage::{FileSource, Resource, Responder, Response};
use mln_engine::video::{
    FrameSink, FrameSlot, GpuFrame, Newest, OpenRequest, VideoFrame, VideoPixels, VideoPlayer, YuvColor,
};
use mln_gfx::Size;

use super::platform_players;

/// The video's size.
const SIZE: Size = Size::new(192, 144);
const FIRST_HALF: [[u8; 3]; 4] = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]];
const SECOND_HALF: [[u8; 3]; 4] = [[0, 255, 255], [255, 0, 255], [255, 255, 0], [0, 0, 0]];

/// The video's bytes, read from the package's directory, which a device has
/// a copy of.
fn video() -> Vec<u8> {
    let path = std::path::Path::new(&std::env::var_os("CARGO_MANIFEST_DIR").expect("the package's directory"))
        .join("testdata/video/quarters-android.mp4");
    std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// Whether `frame` is one of the platform's buffers, as its player decodes
/// into for the GPU.
fn is_platform_buffer(frame: &GpuFrame) -> bool {
    match frame {
        #[cfg(target_os = "android")]
        GpuFrame::AndroidHardwareBuffer { .. } => true,
        #[cfg(target_env = "ohos")]
        GpuFrame::OhosNativeBuffer { .. } => true,
        _ => false,
    }
}

/// Each fixture fits in the first range. The test controls when the decoder gets it.
struct Pending(mpsc::Sender<Responder>);

impl FileSource for Pending {
    fn load(&self, _resource: &Resource, responder: Responder) {
        let _ = self.0.send(responder);
    }

    fn can_request(&self, _resource: &Resource) -> bool {
        true
    }
}

/// A slot that a player pushes to, and a signal of each frame and failure.
struct Frames {
    slot: Arc<FrameSlot>,
    wakes: mpsc::Receiver<()>,
}

impl Frames {
    fn new() -> Frames {
        let slot = FrameSlot::new();
        let (signal, wakes) = mpsc::sync_channel(1);
        slot.set_waker(Some(Arc::new(move || {
            let _ = signal.try_send(());
        })));
        Frames { slot, wakes }
    }

    /// The first frame after generation `seen` that `accept` takes.
    #[track_caller]
    fn wait_for(&self, seen: u64, accept: impl Fn(&VideoFrame) -> bool) -> Newest {
        loop {
            if let Some(failure) = self.slot.failure() {
                panic!("the video failed: {failure}");
            }
            if let Some(newest) = self.slot.newer_than(seen)
                && newest.generation > seen
                && accept(&newest.frame)
            {
                return newest;
            }
            self.wakes.recv().unwrap();
        }
    }

    /// Waits until the slot fails.
    fn wait_for_failure(&self) -> String {
        loop {
            if let Some(failure) = self.slot.failure() {
                return failure;
            }
            self.wakes.recv().unwrap();
        }
    }
}

/// Pause before the decoder can see the first byte.
fn paused(cpu: bool, millis: u64) -> (Box<dyn VideoPlayer>, Frames) {
    let (mut player, frames, responder) = open(cpu);
    player.pause();
    if millis > 0 {
        player.seek(Duration::from_millis(millis));
    }
    responder.send(Response::ok(Arc::new(video())));
    (player, frames)
}

/// Opens the player and holds its first read.
fn open(cpu: bool) -> (Box<dyn VideoPlayer>, Frames, Responder) {
    let (requests, pending) = mpsc::channel();
    let frames = Frames::new();
    if cpu {
        frames.slot.refuse_gpu_frames();
    }
    let request = OpenRequest {
        urls: vec!["file:///quarters.mp4?token=private".to_owned()],
        file_source: Some(Arc::new(Pending(requests))),
        url_transform: None,
        frames: FrameSink::new(Arc::clone(&frames.slot)),
    };
    let player = platform_players().open(request).unwrap();
    (player, frames, pending.recv().unwrap())
}

fn time_of(frame: &VideoFrame) -> f64 {
    frame.time.expect("the frame's time")
}

/// The RGB color at the center of each quarter of a frame in memory.
fn quarters(frame: &VideoFrame) -> [[f32; 3]; 4] {
    let (width, height) = (frame.size.width as usize, frame.size.height as usize);
    let sample = |x: usize, y: usize| -> ([u8; 3], YuvColor) {
        match &frame.pixels {
            VideoPixels::I420 { y: luma, u, v, color } => {
                let chroma = (y / 2) * u.stride + x / 2;
                ([luma.data[y * luma.stride + x], u.data[chroma], v.data[(y / 2) * v.stride + x / 2]], *color)
            }
            VideoPixels::Nv12 { y: luma, uv, color } => {
                let chroma = (y / 2) * uv.stride + (x / 2) * 2;
                ([luma.data[y * luma.stride + x], uv.data[chroma], uv.data[chroma + 1]], *color)
            }
            other => panic!("a frame in memory, not {other:?}"),
        }
    };
    [(1, 1), (3, 1), (1, 3), (3, 3)].map(|(qx, qy)| {
        let (yuv, color) = sample(width * qx / 4, height * qy / 4);
        let samples = yuv.map(|s| f32::from(s) / 255.0);
        color.to_rgb_rows().map(|row| {
            let rgb = row[0] * samples[0] + row[1] * samples[1] + row[2] * samples[2] + row[3];
            (rgb * 255.0).clamp(0.0, 255.0)
        })
    })
}

fn shows(frame: &VideoFrame, expected: [[u8; 3]; 4]) -> bool {
    quarters(frame)
        .iter()
        .zip(expected)
        .all(|(actual, expected)| actual.iter().zip(expected).all(|(a, e)| (a - f32::from(e)).abs() < 24.0))
}

/// Whether this system's `OH_AVSource` cannot load its own `DataStreamSource`
/// plugin. On the `OpenHarmony` 6.1 `x86_64` emulator image,
/// `libmedia_foundation.z.so` was compiled with `HST_PLUGIN_PATH` set to the
/// 32-bit path `/system/lib/media/media_plugins` even though the plugins live
/// in `/system/lib64/media/media_plugins`, so every `OH_AVSource` call fails
/// before reading any bytes.
fn avsource_plugins_broken() -> bool {
    #[cfg(all(target_env = "ohos", target_arch = "x86_64"))]
    {
        const BROKEN_DIR: &[u8] = b"/system/lib/media/media_plugins";
        let plugin = std::path::Path::new("/system/lib/media/media_plugins/libmedia_plugin_DataStreamSource.z.so");
        if plugin.exists() {
            return false;
        }
        let broken = std::fs::read("/system/lib64/platformsdk/libmedia_foundation.z.so")
            .is_ok_and(|bytes| bytes.windows(BROKEN_DIR.len()).any(|window| window == BROKEN_DIR));
        if broken {
            eprintln!(
                "OpenHarmony x86_64 emulator's libmedia_foundation.z.so looks for plugins in /system/lib/media/media_plugins"
            );
        }
        broken
    }
    #[cfg(not(all(target_env = "ohos", target_arch = "x86_64")))]
    {
        false
    }
}

#[test]
fn frames_in_memory_show_the_video_and_loop() {
    if avsource_plugins_broken() {
        return;
    }
    let (mut player, frames) = paused(true, 0);
    let first = frames.wait_for(0, |_| true);
    assert_eq!(SIZE, first.frame.size);
    assert!(shows(&first.frame, FIRST_HALF), "the first frame shows {:?}", quarters(&first.frame));
    player.play();
    let second_half = frames.wait_for(first.generation, |frame| time_of(frame) >= 0.6);
    assert!(shows(&second_half.frame, SECOND_HALF), "a later frame shows {:?}", quarters(&second_half.frame));
    // The video starts over after a second.
    let again = frames.wait_for(second_half.generation, |frame| time_of(frame) < 0.2);
    assert!(shows(&again.frame, FIRST_HALF), "the video started over with {:?}", quarters(&again.frame));
}

#[test]
fn frames_for_the_gpu_are_platform_buffers_until_refused() {
    if avsource_plugins_broken() {
        return;
    }
    let (_player, frames, read) = open(false);
    read.send(Response::ok(Arc::new(video())));
    let first = frames.wait_for(0, |_| true);
    assert_eq!(SIZE, first.frame.size);
    match &first.frame.pixels {
        VideoPixels::Gpu(frame) => {
            let gpu_frame = frame.downcast_ref::<GpuFrame>().expect("a GpuFrame");
            assert!(is_platform_buffer(gpu_frame), "a platform buffer, not {gpu_frame:?}");
        }
        other => panic!("a frame for the GPU, not {other:?}"),
    }
    // Frames keep coming, and the old ones go back.
    let later = frames.wait_for(first.generation + 10, |_| true);
    drop(first);
    frames.slot.refuse_gpu_frames();
    let in_memory = frames.wait_for(later.generation, |frame| !matches!(frame.pixels, VideoPixels::Gpu(_)));
    assert_eq!(SIZE, in_memory.frame.size);
}

#[test]
fn a_rotated_track_displays_upright_even_when_the_renderer_accepts_gpu_frames() {
    if avsource_plugins_broken() {
        return;
    }
    let (mut player, frames, read) = open(false);
    player.pause();
    let mut bytes = video();
    // In this MP4's version-0 track header the display matrix starts 44 bytes
    // after the tkhd tag. Give it a clockwise quarter turn in 16.16 fixed point.
    let matrix = bytes.windows(4).position(|tag| tag == b"tkhd").unwrap() + 44;
    let turn = [0_i32, 1, 0, -1, 0].map(|n| (n << 16).to_be_bytes());
    bytes[matrix..matrix + 20].copy_from_slice(turn.as_flattened());
    read.send(Response::ok(Arc::new(bytes)));
    let first = frames.wait_for(0, |_| true);
    let [red, green, blue, white] = FIRST_HALF;
    assert_eq!(first.frame.size, Size::new(SIZE.height, SIZE.width));
    assert!(shows(&first.frame, [blue, red, white, green]));
}

#[test]
fn a_paused_player_sends_its_frame_in_memory_once_refused() {
    if avsource_plugins_broken() {
        return;
    }
    let (_player, frames) = paused(false, 750);
    let first = frames.wait_for(0, |_| true);
    assert!(matches!(first.frame.pixels, VideoPixels::Gpu(_)));
    assert!((0.74..0.8).contains(&time_of(&first.frame)));
    let paused = first.generation;
    drop(first);
    frames.slot.refuse_gpu_frames();
    let in_memory = frames.wait_for(paused, |frame| !matches!(frame.pixels, VideoPixels::Gpu(_)));
    assert!(shows(&in_memory.frame, SECOND_HALF));
    assert_eq!(SIZE, in_memory.frame.size);
}

#[test]
fn a_paused_seek_shows_the_frame_there() {
    if avsource_plugins_broken() {
        return;
    }
    for cpu in [true, false] {
        // The test keeps no more frames than the map does, which hold the
        // decoder's buffers.
        let (mut player, frames) = paused(cpu, 0);
        let paused = frames.wait_for(0, |_| true).generation;
        player.seek(Duration::from_millis(750));
        let seeked = frames.wait_for(paused, |_| true);
        let time = time_of(&seeked.frame);
        assert!((0.74..0.8).contains(&time), "the seek showed the frame at {time}");
        if cpu {
            assert!(shows(&seeked.frame, SECOND_HALF), "the seek showed {:?}", quarters(&seeked.frame));
        }
        let seeked = seeked.generation;
        assert_eq!(seeked, paused + 1);

        // A seek past the end shows the last frame.
        player.seek(Duration::from_secs(5));
        let last = frames.wait_for(seeked, |_| true);
        let time = time_of(&last.frame);
        assert!((0.95..1.0).contains(&time), "the seek past the end showed the frame at {time}");
        let last = last.generation;

        player.play();
        frames.wait_for(last, |frame| time_of(frame) < 0.1);
    }
}

#[test]
fn a_file_that_isnt_a_video_fails() {
    for response in [Response::ok(Arc::new(vec![7; 4096])), Response::not_found("no such video")] {
        let (_player, frames, read) = open(false);
        read.send(response);
        assert!(!frames.wait_for_failure().contains("private"));
        assert!(frames.slot.newest().is_none());
    }
}

#[test]
fn dropping_the_player_is_prompt() {
    let (player, _frames, read) = open(false);
    drop(player);
    assert!(read.is_cancelled());

    if avsource_plugins_broken() {
        return;
    }
    let (player, frames, read) = open(false);
    read.send(Response::ok(Arc::new(video())));
    frames.wait_for(0, |_| true);
    drop(player);
}
