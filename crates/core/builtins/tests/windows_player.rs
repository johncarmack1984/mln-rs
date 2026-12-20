// Media Foundation's player (`platform_players` on Windows), playing
// testdata/video/quarters-windows.mp4 through a FileSource: a 128x128 H.264
// video of one second at 30 frames a second whose quarters are red, green,
// blue and white for its first half, and mirrored left to right for its
// second.

#![cfg(windows)]
#![expect(unsafe_code, reason = "the tests read shared D3D11 textures through the windows crate")]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use mln_builtins::sources::video::platform_players;
use mln_engine::storage::{FileSource, Resource, Responder, Response};
use mln_engine::video::{FrameSink, FrameSlot, GpuFrame, Newest, OpenRequest, VideoPixels, VideoPlayer};
use mln_gfx::Size;
use parking_lot::{Condvar, Mutex};

/// Where the fixture is.
fn fixture_path() -> PathBuf {
    let manifest = std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    PathBuf::from(manifest).join("testdata/video/quarters-windows.mp4")
}

const SIZE: Size = Size::new(128, 128);
const FRAMES: u32 = 30;
/// The quarters' colors: top left, top right, bottom left, bottom right.
const QUARTERS: [[u8; 3]; 4] = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]];

/// The color of `(x, y)` in the frame `index`, mirrored in the second half.
fn color(index: u32, x: u32, y: u32) -> [u8; 3] {
    let right = (x >= SIZE.width / 2) != (index >= FRAMES / 2);
    QUARTERS[usize::from(right) + 2 * usize::from(y >= SIZE.height / 2)]
}

/// Serves `bytes` as a local file or HTTP server: ranges clipped to EOF, the size known.
struct Bytes(Arc<Vec<u8>>);

impl FileSource for Bytes {
    fn load(&self, resource: &Resource, responder: Responder) {
        let (first, last) = resource.data_range.unwrap_or((0, self.0.len() as u64 - 1));
        let data: Vec<u8> = self.0.iter().copied().skip(first as usize).take((last - first + 1) as usize).collect();
        let response = Response {
            body: mln_engine::storage::ResponseBody::Data(Arc::new(data)),
            total_size: Some(self.0.len() as u64),
            ..Response::default()
        };
        std::thread::spawn(move || responder.send(response));
    }

    fn can_request(&self, _resource: &Resource) -> bool {
        true
    }
}

/// Never answers, and says when a load starts.
struct Never(Mutex<std::sync::mpsc::SyncSender<()>>);

impl FileSource for Never {
    fn load(&self, _resource: &Resource, responder: Responder) {
        std::mem::forget(responder);
        let _ = self.0.lock().try_send(());
    }

    fn can_request(&self, _resource: &Resource) -> bool {
        true
    }
}

/// A slot's frames and failures, as they arrive.
#[derive(Default)]
struct Arrivals {
    count: Mutex<u64>,
    arrived: Condvar,
}

/// A slot, and what wakes the tests that wait on it.
struct Watched {
    slot: Arc<FrameSlot>,
    arrivals: Arc<Arrivals>,
}

impl std::ops::Deref for Watched {
    type Target = FrameSlot;

    fn deref(&self) -> &FrameSlot {
        &self.slot
    }
}

impl Watched {
    /// Waits, waking with each frame and failure, for `until` to return
    /// something.
    fn wait<T>(&self, _what: &str, mut until: impl FnMut(&FrameSlot) -> Option<T>) -> T {
        let mut count = self.arrivals.count.lock();
        loop {
            if let Some(value) = until(&self.slot) {
                return value;
            }
            self.arrivals.arrived.wait(&mut count);
        }
    }
}

fn open_urls(urls: Vec<String>, file_source: Arc<dyn FileSource>, gpu: bool) -> (Watched, Box<dyn VideoPlayer>) {
    let slot = FrameSlot::new();
    if !gpu {
        slot.refuse_gpu_frames();
    }
    let arrivals = Arc::new(Arrivals::default());
    let woken = Arc::clone(&arrivals);
    slot.set_waker(Some(Arc::new(move || {
        *woken.count.lock() += 1;
        woken.arrived.notify_all();
    })));
    let request = OpenRequest {
        urls,
        file_source: Some(file_source),
        url_transform: None,
        frames: FrameSink::new(Arc::clone(&slot)),
    };
    let player = platform_players().open(request).expect("a player");
    (Watched { slot, arrivals }, player)
}

fn open_url(url: &str, file_source: Arc<dyn FileSource>, gpu: bool) -> (Watched, Box<dyn VideoPlayer>) {
    open_urls(vec![url.to_owned()], file_source, gpu)
}

fn open(file_source: Arc<dyn FileSource>, gpu: bool) -> (Watched, Box<dyn VideoPlayer>) {
    open_url("https://example.com/quarters.mp4", file_source, gpu)
}

fn fixture() -> Arc<dyn FileSource> {
    let path = fixture_path();
    let bytes = std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    Arc::new(Bytes(Arc::new(bytes)))
}

/// The first frame newer than `seen` that `accept` takes, within the
/// tests' patience.
fn wait_for(slot: &Watched, seen: u64, accept: impl Fn(&Newest) -> bool) -> Newest {
    let mut seen = seen;
    slot.wait("a frame", |slot| {
        assert_eq!(None, slot.failure(), "the video failed");
        let newest = slot.newer_than(seen)?;
        seen = newest.generation;
        accept(&newest).then_some(newest)
    })
}

/// The index of the fixture's frame at `time`.
fn index_at(time: f64) -> u32 {
    ((time * f64::from(FRAMES)).round() as u32).min(FRAMES - 1)
}

/// Checks the center of each quarter of `rgba`, rows `stride` bytes apart,
/// against the frame `index`.
fn assert_quarters(rgba: &[u8], stride: usize, index: u32) {
    for (x, y) in [(1, 1), (3, 1), (1, 3), (3, 3)] {
        let (px, py) = (SIZE.width * x / 4, SIZE.height * y / 4);
        let at = py as usize * stride + px as usize * 4;
        let actual = &rgba[at..at + 4];
        let expected = color(index, px, py);
        for channel in 0..3 {
            let difference = actual[channel].abs_diff(expected[channel]);
            assert!(difference <= 24, "frame {index} at ({px}, {py}): {actual:?}, expected {expected:?}");
        }
        assert_eq!(255, actual[3]);
    }
}

fn assert_cpu_frame(newest: &Newest) {
    let frame = &newest.frame;
    assert_eq!(SIZE, frame.size);
    let VideoPixels::Image(mln_engine::image::ImageFrame::Pixels(plane)) = &frame.pixels else {
        panic!("a frame in memory, not {:?}", frame.pixels)
    };
    assert_quarters(&plane.data, plane.size.width as usize * 4, index_at(frame.time.expect("the frame's time")));
}

#[test]
fn frames_in_memory_have_the_videos_size_and_colors() {
    let (slot, _player) = open(fixture(), false);
    assert_cpu_frame(&wait_for(&slot, 0, |_| true));
    // A frame of the second half, which plays on.
    assert_cpu_frame(&wait_for(&slot, 0, |newest| newest.frame.time.is_some_and(|time| time > 0.6)));
}

#[test]
fn urls_with_query_and_fragment_still_resolve_their_container() {
    let (slot, _player) = open_url("https://example.com/quarters.mp4?token=abc#t=1", fixture(), false);
    assert_cpu_frame(&wait_for(&slot, 0, |_| true));
}

#[test]
fn gpu_frames_share_textures_of_the_videos_colors() {
    let (slot, mut player) = open(fixture(), true);
    let newest = wait_for(&slot, 0, |_| true);
    let frame = &newest.frame;
    assert_eq!(SIZE, frame.size);
    let VideoPixels::Gpu(native) = &frame.pixels else { panic!("expected a GPU frame") };
    let Some(GpuFrame::DxgiSharedHandle { handle, .. }) = native.downcast_ref::<GpuFrame>() else {
        panic!("a shared texture, not {:?}", frame.pixels)
    };
    let (rgba, stride) = d3d11::read_shared(handle, SIZE);
    assert_quarters(&rgba, stride, index_at(frame.time.expect("the frame's time")));

    // Refusing GPU frames while paused must wake the player via its refusal
    // callback and deliver a CPU replacement frame.
    player.pause();
    player.seek(Duration::from_secs_f64(0.2));
    let paused_gpu = wait_for(&slot, newest.generation, |n| n.frame.time.is_some_and(|at| (at - 0.2).abs() < 0.05));
    slot.slot.refuse_gpu_frames();
    let replacement = wait_for(&slot, paused_gpu.generation, |_| true);
    assert_cpu_frame(&replacement);
}

#[test]
fn a_paused_seek_sends_the_frame_there() {
    let (slot, mut player) = open(fixture(), false);
    let first = wait_for(&slot, 0, |_| true);
    player.pause();
    let mut seen = first.generation;
    for time in [0.8, 0.2] {
        player.seek(Duration::from_secs_f64(time));
        let newest = wait_for(&slot, seen, |newest| newest.frame.time.is_some_and(|at| (at - time).abs() < 0.05));
        assert_cpu_frame(&newest);
        seen = newest.generation;
    }
    // Seeking again to the current position while paused must not latch frame
    // delivery, and resuming during an in-flight seek must not expose the
    // pre-seek frame at the new timestamp.
    player.seek(Duration::from_secs_f64(0.2));
    let same = wait_for(&slot, seen, |newest| newest.frame.time.is_some_and(|at| (at - 0.2).abs() < 0.05));
    assert_cpu_frame(&same);
    player.seek(Duration::from_secs_f64(0.8));
    player.play();
    let resumed = wait_for(&slot, same.generation, |newest| {
        assert_cpu_frame(newest);
        newest.frame.time.is_some_and(|at| at > 0.6)
    });
    assert_cpu_frame(&resumed);
}

/// A minimal valid 0.1s silent 44.1kHz mono 16-bit PCM WAV (audio-only).
fn silent_wav() -> Vec<u8> {
    let data_len = 4410u32 * 2;
    let mut wav = Vec::with_capacity(44 + data_len as usize);
    for chunk in [
        b"RIFF".as_slice(),
        &(36 + data_len).to_le_bytes(),
        b"WAVEfmt ",
        &16u32.to_le_bytes(),
        &1u16.to_le_bytes(),
        &1u16.to_le_bytes(),
        &44_100u32.to_le_bytes(),
        &(44_100u32 * 2).to_le_bytes(),
        &2u16.to_le_bytes(),
        &16u16.to_le_bytes(),
        b"data",
        &data_len.to_le_bytes(),
    ] {
        wav.extend_from_slice(chunk);
    }
    wav.resize(44 + data_len as usize, 0);
    wav
}

/// Serves different byte payloads by URL.
struct ByUrl(Vec<(String, Arc<Vec<u8>>)>);

impl FileSource for ByUrl {
    fn load(&self, resource: &Resource, responder: Responder) {
        let Some((_, bytes)) = self.0.iter().find(|(url, _)| url == &resource.url) else {
            responder.send(Response::not_found(format!("missing {}", resource.url)));
            return;
        };
        Bytes(Arc::clone(bytes)).load(resource, responder);
    }

    fn can_request(&self, _resource: &Resource) -> bool {
        true
    }
}

#[test]
fn audio_only_media_fails_or_falls_back_to_later_video_url() {
    let audio = Arc::new(silent_wav());
    let (slot, _player) = open_url("https://example.com/audio.wav", Arc::new(Bytes(Arc::clone(&audio))), false);
    let error = slot.wait("the audio-only failure", FrameSlot::failure);
    assert!(!error.is_empty(), "expected audio-only failure message");
    assert!(slot.newest().is_none());

    let video = Arc::new(std::fs::read(fixture_path()).expect("fixture bytes"));
    let source = Arc::new(ByUrl(vec![
        ("https://example.com/audio.wav".to_owned(), audio),
        ("https://example.com/quarters.mp4".to_owned(), video),
    ]));
    let (slot, mut player) = open_urls(
        vec!["https://example.com/audio.wav".to_owned(), "https://example.com/quarters.mp4".to_owned()],
        source,
        false,
    );
    player.pause();
    player.seek(Duration::from_secs_f64(0.8));
    let first = wait_for(&slot, 0, |_| true);
    assert!(
        first.frame.time.is_some_and(|at| at > 0.6),
        "expected fallback to retain seek, got {:?}",
        first.frame.time
    );
    assert_cpu_frame(&first);
}

#[test]
fn a_file_that_isnt_video_fails() {
    let bogus: Vec<u8> = (0..20_000_u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
    let (slot, _player) = open(Arc::new(Bytes(Arc::new(bogus))), true);
    slot.wait("the bogus video's failure", FrameSlot::failure);
    assert!(slot.newest().is_none());
}

#[test]
fn dropping_a_player_is_prompt() {
    let (slot, player) = open(fixture(), true);
    wait_for(&slot, 0, |_| true);
    drop(player);

    // A player whose bytes never come.
    let (loading, loads) = std::sync::mpsc::sync_channel(1);
    let (_slot, player) = open(Arc::new(Never(Mutex::new(loading))), true);
    loads.recv().expect("the video's bytes were asked for");
    drop(player);
}

mod d3d11 {
    use std::os::windows::io::{AsRawHandle as _, OwnedHandle};

    use mln_gfx::Size;
    use windows::Win32::Foundation::{HANDLE, HMODULE};
    use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP};
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE,
        D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING, D3D11CreateDevice, ID3D11Device1,
        ID3D11Texture2D,
    };
    use windows::core::Interface as _;

    /// The texture of a shared handle's pixels as RGBA, and its stride.
    pub(super) fn read_shared(handle: &OwnedHandle, size: Size) -> (Vec<u8>, usize) {
        let (mut device, mut context) = (None, None);
        // SAFETY: the calls fill their out-pointers, and the mapping holds
        // `size.height` rows `RowPitch` bytes apart until the unmap.
        unsafe {
            for driver in [D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP] {
                if D3D11CreateDevice(
                    None,
                    driver,
                    HMODULE::default(),
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    None,
                    D3D11_SDK_VERSION,
                    Some(&raw mut device),
                    None,
                    Some(&raw mut context),
                )
                .is_ok()
                {
                    break;
                }
            }
            let (device, context) = (device.expect("a D3D11 device"), context.expect("a D3D11 context"));
            let device: ID3D11Device1 = device.cast().expect("ID3D11Device1");
            let shared: ID3D11Texture2D =
                device.OpenSharedResource1(HANDLE(handle.as_raw_handle())).expect("the shared texture");
            let mut desc = D3D11_TEXTURE2D_DESC::default();
            shared.GetDesc(&raw mut desc);
            assert_eq!((size.width, size.height), (desc.Width, desc.Height));
            desc.Usage = D3D11_USAGE_STAGING;
            desc.BindFlags = 0;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
            desc.MiscFlags = 0;
            let mut staging: Option<ID3D11Texture2D> = None;
            device.CreateTexture2D(&raw const desc, None, Some(&raw mut staging)).expect("a staging texture");
            let staging = staging.expect("a staging texture");
            context.CopyResource(&staging, &shared);
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&raw mut mapped)).expect("a mapping");
            let stride = size.width as usize * 4;
            let mut rgba = vec![0; stride * size.height as usize];
            for (row, out) in rgba.chunks_exact_mut(stride).enumerate() {
                let bgra =
                    std::slice::from_raw_parts(mapped.pData.cast::<u8>().add(row * mapped.RowPitch as usize), stride);
                for (pixel, bgra) in out.as_chunks_mut::<4>().0.iter_mut().zip(bgra.as_chunks::<4>().0) {
                    pixel.copy_from_slice(&[bgra[2], bgra[1], bgra[0], bgra[3]]);
                }
            }
            context.Unmap(&staging, 0);
            (rgba, stride)
        }
    }
}
