//! Video sources on Windows, played by Media Foundation's media engine.
//!
//! Each player runs a thread that owns an `IMFMediaEngine` in frame-server
//! mode, on a D3D11 device of its own made for video (falling back to WARP
//! when no hardware adapter is available). The engine reads the video through
//! an `IMFByteStream` over a [`ByteSource`], decodes it (in hardware where the
//! device can) and converts each frame to BGRA in a D3D11 texture. The player
//! shares that texture with the renderer through an NT handle
//! ([`GpuFrame::DxgiSharedHandle`]), or copies it to memory once a renderer
//! refused GPU frames.

#![expect(unsafe_code, reason = "Media Foundation and D3D11 through the windows crate are the FFI here")]

use std::os::windows::io::{FromRawHandle as _, OwnedHandle};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, LazyLock};
use std::thread::JoinHandle;
use std::time::Duration;

use libloading::os::windows::{LOAD_LIBRARY_SEARCH_SYSTEM32, Library};
use mln_engine::storage::FileSource;
use mln_engine::video::{
    ByteSource, FrameSink, GpuFrame, OpenRequest, PlaneLayout, VideoFrame, VideoPixels, VideoPlayer, VideoPlayers,
    YuvColor,
};
use mln_gfx::Size;
use mln_style::time::Instant;
use parking_lot::{Condvar, Mutex};
use windows::Win32::Foundation::{E_FAIL, HMODULE, RECT, S_OK};
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_FLAG, D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_CPU_ACCESS_READ,
    D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_CREATE_DEVICE_VIDEO_SUPPORT, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE,
    D3D11_QUERY_DESC, D3D11_QUERY_EVENT, D3D11_RESOURCE_MISC_FLAG, D3D11_RESOURCE_MISC_SHARED,
    D3D11_RESOURCE_MISC_SHARED_NTHANDLE, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE, D3D11_USAGE_DEFAULT,
    D3D11_USAGE_STAGING, D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Multithread, ID3D11Query,
    ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{DXGI_SHARED_RESOURCE_READ, DXGI_SHARED_RESOURCE_WRITE, IDXGIResource1};
use windows::Win32::Media::MediaFoundation::{
    CLSID_MFMediaEngineClassFactory, IMFAsyncCallback, IMFAsyncResult, IMFAttributes, IMFByteStream,
    IMFDXGIDeviceManager, IMFMediaEngine, IMFMediaEngineClassFactory, IMFMediaEngineEx, IMFMediaEngineNotify,
    MF_MEDIA_ENGINE_CALLBACK, MF_MEDIA_ENGINE_DXGI_MANAGER, MF_MEDIA_ENGINE_EVENT_ERROR,
    MF_MEDIA_ENGINE_EVENT_LOADEDMETADATA, MF_MEDIA_ENGINE_READY_HAVE_METADATA, MF_MEDIA_ENGINE_VIDEO_OUTPUT_FORMAT,
    MF_VERSION, MFARGB, MFSTARTUP_LITE,
};
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize,
};
use windows::core::{BOOL, BSTR, HRESULT, IUnknown, Interface as _, Ref};

/// Windows N without the Media Feature Pack lacks `mfplat.dll`. Load it on
/// the first player's thread and keep it alive for every async callback.
static MFPLAT: LazyLock<Result<MfPlat, libloading::Error>> = LazyLock::new(|| {
    // SAFETY: only load the system DLL. The signatures below match mfapi.h,
    // with Ref for borrowed COM pointers and Option for interface outputs.
    unsafe {
        let library = Library::load_with_flags("mfplat.dll", LOAD_LIBRARY_SEARCH_SYSTEM32)?;
        Ok(MfPlat {
            startup: *library.get(b"MFStartup")?,
            shutdown: *library.get(b"MFShutdown")?,
            create_manager: *library.get(b"MFCreateDXGIDeviceManager")?,
            create_attributes: *library.get(b"MFCreateAttributes")?,
            create_async_result: *library.get(b"MFCreateAsyncResult")?,
            invoke_callback: *library.get(b"MFInvokeCallback")?,
            _library: library,
        })
    }
});

struct MfPlat {
    _library: Library,
    startup: unsafe extern "system" fn(u32, u32) -> HRESULT,
    shutdown: unsafe extern "system" fn() -> HRESULT,
    create_manager: unsafe extern "system" fn(*mut u32, *mut Option<IMFDXGIDeviceManager>) -> HRESULT,
    create_attributes: unsafe extern "system" fn(*mut Option<IMFAttributes>, u32) -> HRESULT,
    create_async_result: unsafe extern "system" fn(
        Ref<'_, IUnknown>,
        Ref<'_, IMFAsyncCallback>,
        Ref<'_, IUnknown>,
        *mut Option<IMFAsyncResult>,
    ) -> HRESULT,
    invoke_callback: unsafe extern "system" fn(Ref<'_, IMFAsyncResult>) -> HRESULT,
}

/// How often a player's thread asks the engine whether a new frame is due,
/// and takes commands: more often than any video's frame rate.
const TICK: Duration = Duration::from_millis(4);

/// Maximum time to wait for the D3D11 event query confirming a frame write.
const FINISH_TIMEOUT: Duration = Duration::from_secs(2);

/// Quick yield polls before sleeping on the stop signal while waiting for a
/// D3D11 event query.
const FINISH_SPIN_POLLS: u32 = 16;

/// Media Foundation's players.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MediaFoundationPlayers;

impl VideoPlayers for MediaFoundationPlayers {
    fn open(&self, request: OpenRequest) -> Result<Box<dyn VideoPlayer>, String> {
        let OpenRequest { urls, file_source, frames, .. } = request;
        let file_source = file_source.ok_or("the map has no storage to read the video through")?;
        if urls.is_empty() {
            return Err("the video source has no URLs".to_owned());
        }
        let (commands, receiver) = mpsc::channel();
        let control = Arc::new(Control::default());
        let thread_control = Arc::clone(&control);
        let thread_frames = frames.clone();
        let thread_commands = commands.clone();
        let thread = std::thread::Builder::new()
            .name("mln-video".to_owned())
            .spawn(move || run(&urls, &file_source, &thread_frames, &receiver, &thread_commands, &thread_control))
            .map_err(|error| format!("the video's thread didn't start: {error}"))?;
        let refusal_wake = commands.clone();
        frames.on_gpu_frames_refused(move |_| {
            let _ = refusal_wake.send(Command::RefuseGpuFrames);
        });
        Ok(Box::new(MediaFoundationPlayer { commands, control, thread: Some(thread) }))
    }
}

#[derive(Clone, Copy)]
enum Command {
    SetPaused(bool),
    Seek(Duration),
    RefuseGpuFrames,
    Event(usize, EngineEvent),
    Stop,
}

/// The bytes that a player's engine reads, which dropping the player
/// cancels.
#[derive(Default)]
struct Reading {
    closed: bool,
    bytes: Option<Arc<ByteSource>>,
}

/// Shared stop signal and active [`ByteSource`] between the handle and the
/// player's thread.
#[derive(Default)]
struct Control {
    reading: Mutex<Reading>,
    stopped: Condvar,
}

impl Control {
    /// Publish the new stream unless shutdown raced engine creation.
    fn attach(&self, bytes: &Arc<ByteSource>) {
        let mut reading = self.reading.lock();
        if reading.closed {
            bytes.cancel();
            return;
        }
        reading.bytes = Some(Arc::clone(bytes));
    }

    /// Cancels active reads and wakes any bounded wait on the player thread.
    fn close(&self) {
        {
            let mut reading = self.reading.lock();
            reading.closed = true;
            if let Some(bytes) = reading.bytes.take() {
                bytes.cancel();
            }
        }
        self.stopped.notify_all();
    }

    fn is_closed(&self) -> bool {
        self.reading.lock().closed
    }

    /// Waits up to `timeout` for [`Self::close`], returning whether the player
    /// is now closed.
    fn wait_for_stop(&self, timeout: Duration) -> bool {
        let mut reading = self.reading.lock();
        if reading.closed {
            return true;
        }
        let _ = self.stopped.wait_for(&mut reading, timeout);
        reading.closed
    }
}

struct MediaFoundationPlayer {
    commands: Sender<Command>,
    control: Arc<Control>,
    thread: Option<JoinHandle<()>>,
}

impl VideoPlayer for MediaFoundationPlayer {
    fn play(&mut self) {
        let _ = self.commands.send(Command::SetPaused(false));
    }

    fn pause(&mut self) {
        let _ = self.commands.send(Command::SetPaused(true));
    }

    fn seek(&mut self, position: Duration) {
        let _ = self.commands.send(Command::Seek(position));
    }
}

impl Drop for MediaFoundationPlayer {
    fn drop(&mut self) {
        // Cancel reads and GPU waits first, and send Stop to wake a paused
        // player even if a refusal callback or Notify still holds a Sender.
        self.control.close();
        let _ = self.commands.send(Command::Stop);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Strips any `?query` or `#fragment` from `url` so Media Foundation sees the
/// path's extension when selecting a byte-stream handler.
fn source_url_hint(url: &str) -> &str {
    url.split_once(['?', '#']).map_or(url, |(prefix, _)| prefix)
}

/// Creates a D3D11 device for Media Foundation, trying hardware with video
/// support first, then hardware without video support, then WARP.
fn create_d3d11_device() -> Result<(ID3D11Device, ID3D11DeviceContext), String> {
    let attempts = [
        (D3D_DRIVER_TYPE_HARDWARE, D3D11_CREATE_DEVICE_VIDEO_SUPPORT | D3D11_CREATE_DEVICE_BGRA_SUPPORT),
        (D3D_DRIVER_TYPE_HARDWARE, D3D11_CREATE_DEVICE_BGRA_SUPPORT),
        (D3D_DRIVER_TYPE_WARP, D3D11_CREATE_DEVICE_BGRA_SUPPORT),
    ];
    let mut last_error = None;
    for (driver, flags) in attempts {
        let (mut device, mut context) = (None, None);
        // SAFETY: the call fills the device and its context.
        match unsafe {
            D3D11CreateDevice(
                None,
                driver,
                HMODULE::default(),
                flags,
                None,
                D3D11_SDK_VERSION,
                Some(&raw mut device),
                None,
                Some(&raw mut context),
            )
        } {
            Ok(()) => {
                if let (Some(device), Some(context)) = (device, context) {
                    return Ok((device, context));
                }
            }
            Err(error) => last_error = Some(error),
        }
    }
    Err(last_error.map_or_else(
        || "D3D11 made no device for video".to_owned(),
        |error| format!("D3D11 made no device for video: {error}"),
    ))
}

/// Runs a COM callback body behind a panic boundary so Rust never unwinds
/// across Media Foundation's COM ABI.
fn catch_com<T>(_method: &'static str, work: impl FnOnce() -> windows::core::Result<T>) -> windows::core::Result<T> {
    match mln_engine::exec::panic::catch(work) {
        Ok(result) => result,
        Err(message) => Err(windows::core::Error::new(E_FAIL, message)),
    }
}

/// A player's thread: starts COM and Media Foundation, plays until the
/// player drops, then stops them.
fn run(
    urls: &[String],
    file_source: &Arc<dyn FileSource>,
    frames: &FrameSink,
    commands: &Receiver<Command>,
    wake: &Sender<Command>,
    control: &Control,
) {
    let mf = match MFPLAT.as_ref() {
        Ok(mf) => mf,
        Err(error) => {
            frames.fail(format!("Media Foundation is unavailable (mfplat.dll): {error}"));
            return;
        }
    };
    // SAFETY: the thread joins the multithreaded apartment, which it leaves
    // at its end, after everything of COM it made has dropped.
    if let Err(error) = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.ok() {
        frames.fail(format!("COM didn't start for the video: {error}"));
        return;
    }
    // SAFETY: a plain call, which the thread balances with MFShutdown.
    match unsafe { (mf.startup)(MF_VERSION, MFSTARTUP_LITE) }.ok() {
        Ok(()) => {
            let result = play_urls(mf, urls, file_source, frames, commands, wake, control);
            control.close();
            if let Err(message) = result {
                frames.fail(message);
            }
            // SAFETY: as for MFStartup.
            let _ = unsafe { (mf.shutdown)() };
        }
        Err(error) => frames.fail(format!("Media Foundation didn't start: {error}")),
    }
    // SAFETY: as for CoInitializeEx.
    unsafe { CoUninitialize() };
}

/// The first frame commits the player to a URL. A renderer refusal or
/// sharing failure switches the remaining frames to CPU delivery.
#[derive(Default, PartialEq, Eq)]
enum Output {
    #[default]
    Pending,
    Gpu,
    Cpu,
}

#[derive(Default)]
struct PlaybackState {
    output: Output,
    /// Presentation time of the frame available for transfer, in seconds.
    frame_time: Option<f64>,
    due: bool,
    paused: bool,
    /// `(position, needs_apply)` survives URL fallback even after this engine accepted the seek.
    startup_seek: Option<(Duration, bool)>,
}

/// The media engine of a player, and what it sends frames with.
struct Player<'a> {
    frames: &'a FrameSink,
    control: &'a Control,
    url: usize,
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    engine: IMFMediaEngine,
    cpu_textures: Option<(Size, ID3D11Texture2D, ID3D11Texture2D)>,
    query: ID3D11Query,
    state: PlaybackState,
}

/// An event of the engine, with its parameters.
type EngineEvent = (u32, usize, u32);

/// Why [`Player::gpu_frame`] failed.
enum GpuFrameError {
    /// Creating a shareable texture or exporting its NT handle failed;
    /// non-shared CPU readback may still work on this device.
    Sharing,
    /// Transferring the frame or waiting for GPU completion failed; do not
    /// switch permanently to blocking CPU readback.
    Fatal(String),
}

/// Each URL has its own engine and callback. Late events from a previous
/// engine keep that URL's index even after the replacement has started.
fn play_urls(
    mf: &MfPlat,
    urls: &[String],
    file_source: &Arc<dyn FileSource>,
    frames: &FrameSink,
    commands: &Receiver<Command>,
    wake: &Sender<Command>,
    control: &Control,
) -> Result<(), String> {
    let failed = |what: &'static str| move |error: windows::core::Error| format!("{what}: {error}");
    let (device, context) = create_d3d11_device()?;
    let mut token = 0;
    let mut manager: Option<IMFDXGIDeviceManager> = None;
    let mut query = None;
    let desc = D3D11_QUERY_DESC { Query: D3D11_QUERY_EVENT, MiscFlags: 0 };
    // SAFETY: the device and context outlive the engines. Multithread
    // protection serializes their use of the shared immediate context.
    let (manager, factory) = unsafe {
        let _ = context.cast::<ID3D11Multithread>().map_err(failed("ID3D11Multithread"))?.SetMultithreadProtected(true);
        device.CreateQuery(&raw const desc, Some(&raw mut query)).map_err(failed("a D3D11 query"))?;
        (mf.create_manager)(&raw mut token, &raw mut manager).ok().map_err(failed("MFCreateDXGIDeviceManager"))?;
        let manager = manager.ok_or("Media Foundation made no DXGI device manager")?;
        manager.ResetDevice(&device, token).map_err(failed("IMFDXGIDeviceManager::ResetDevice"))?;
        let factory: IMFMediaEngineClassFactory =
            CoCreateInstance(&CLSID_MFMediaEngineClassFactory, None, CLSCTX_INPROC_SERVER)
                .map_err(failed("Media Foundation has no media engine"))?;
        (manager, factory)
    };
    let query = query.ok_or("D3D11 made no query")?;
    let mut state = PlaybackState::default();
    let mut last_error = "no URL left to play".to_owned();
    for (index, url) in urls.iter().enumerate() {
        if control.is_closed() {
            return Ok(());
        }
        let notify: IMFMediaEngineNotify = Notify::new(wake.clone(), index).into();
        let mut attributes: Option<IMFAttributes> = None;
        // SAFETY: the callback and DXGI manager are live COM objects.
        let engine = unsafe {
            (mf.create_attributes)(&raw mut attributes, 3).ok().map_err(failed("MFCreateAttributes"))?;
            let attributes = attributes.ok_or("Media Foundation made no attributes")?;
            attributes.SetUnknown(&MF_MEDIA_ENGINE_DXGI_MANAGER, &manager).map_err(failed("the DXGI manager"))?;
            attributes.SetUnknown(&MF_MEDIA_ENGINE_CALLBACK, &notify).map_err(failed("the engine's callback"))?;
            attributes
                .SetUINT32(&MF_MEDIA_ENGINE_VIDEO_OUTPUT_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM.0 as u32)
                .map_err(failed("the engine's output format"))?;
            factory.CreateInstance(0, &attributes).map_err(failed("the media engine didn't start"))?
        };
        let bytes = Arc::new(ByteSource::new(Arc::clone(file_source), url));
        control.attach(&bytes);
        let mut player = Player {
            frames,
            control,
            url: index,
            device: device.clone(),
            context: context.clone(),
            engine,
            cpu_textures: None,
            query: query.clone(),
            state,
        };
        let result = player.open(url, &bytes).and_then(|()| player.play(commands));
        bytes.cancel();
        // SAFETY: no pending read can hold up shutdown, and this engine is never reused.
        let _ = unsafe { player.engine.Shutdown() };
        let Err(error) = result else { return Ok(()) };
        if control.is_closed() {
            return Ok(());
        }
        if player.state.output != Output::Pending {
            return Err(error);
        }
        last_error = error;
        state = PlaybackState {
            paused: player.state.paused,
            startup_seek: player.state.startup_seek.map(|(position, _)| (position, true)),
            ..PlaybackState::default()
        };
    }
    Err(last_error)
}

impl Player<'_> {
    fn open(&self, url: &str, bytes: &Arc<ByteSource>) -> Result<(), String> {
        let stream: IMFByteStream = com::ByteStream::new(Arc::clone(bytes)).into();
        // SAFETY: these calls configure a fresh engine before playback starts.
        unsafe {
            self.engine.SetMuted(true).map_err(|error| format!("muting the video: {error}"))?;
            self.engine.SetLoop(true).map_err(|error| format!("looping the video: {error}"))?;
            self.engine.SetAutoPlay(!self.state.paused).map_err(|error| format!("playing the video: {error}"))?;
            let engine: IMFMediaEngineEx = self.engine.cast().map_err(|error| format!("IMFMediaEngineEx: {error}"))?;
            engine
                .SetSourceFromByteStream(&stream, &BSTR::from(source_url_hint(url)))
                .map_err(|error| format!("opening video {}: {error}", self.url))?;
        }
        Ok(())
    }

    fn is_idle(&self) -> bool {
        let s = &self.state;
        s.paused && s.output != Output::Pending && !s.due && !matches!(s.startup_seek, Some((_, true)))
    }

    /// Plays until the player drops or this URL fails.
    fn play(&mut self, commands: &Receiver<Command>) -> Result<(), String> {
        loop {
            let first = if self.is_idle() {
                commands.recv().map_err(|_| RecvTimeoutError::Disconnected)
            } else {
                commands.recv_timeout(TICK)
            };
            let first = match first {
                Ok(command) => Some(command),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
            };
            for command in first.into_iter().chain(commands.try_iter()) {
                match command {
                    Command::Stop => return Ok(()),
                    Command::SetPaused(paused) => self.set_paused(paused),
                    Command::Seek(position) => self.seek(position),
                    Command::RefuseGpuFrames => self.state.due |= self.state.output == Output::Gpu,
                    Command::Event(attempt, event) if attempt == self.url => self.event(event)?,
                    Command::Event(..) => {}
                }
            }
            if self.control.is_closed() {
                return Ok(());
            }
            self.tick()?;
        }
    }

    fn set_paused(&mut self, paused: bool) {
        self.state.paused = paused;
        // SAFETY: plain calls of the live engine.
        let _ = unsafe {
            let _ = self.engine.SetAutoPlay(!paused);
            if paused { self.engine.Pause() } else { self.engine.Play() }
        };
    }

    fn seek(&mut self, position: Duration) {
        // SAFETY: a plain query of the live engine.
        let ready = unsafe { self.engine.GetReadyState() } >= MF_MEDIA_ENGINE_READY_HAVE_METADATA.0 as u16;
        self.state.startup_seek = (self.state.output == Output::Pending || !ready).then_some((position, !ready));
        if ready {
            self.apply_seek(position);
        }
    }

    fn apply_seek(&mut self, position: Duration) {
        // SAFETY: a plain call of the live engine.
        if unsafe { self.engine.SetCurrentTime(position.as_secs_f64()) }.is_ok() {
            // An asynchronous seek invalidates the old frame. A seek to
            // the current position can finish without decoding another.
            // SAFETY: a plain query of the live engine.
            if unsafe { self.engine.IsSeeking() }.as_bool() {
                self.state.frame_time = None;
            }
            self.state.due = true;
        }
    }

    fn event(&mut self, (event, code, status): EngineEvent) -> Result<(), String> {
        match event as i32 {
            event if event == MF_MEDIA_ENGINE_EVENT_ERROR.0 => {
                let status = HRESULT(status as i32);
                let reason = match code {
                    1 => "it was aborted",
                    2 => "its bytes didn't load",
                    3 => "it doesn't decode",
                    4 => "its format isn't supported",
                    5 => "it's encrypted",
                    _ => "the media engine failed",
                };
                return Err(format!("video {} failed: {reason} ({})", self.url, status.message()));
            }
            event if event == MF_MEDIA_ENGINE_EVENT_LOADEDMETADATA.0 => {
                // SAFETY: a plain query of the live engine.
                if !unsafe { self.engine.HasVideo() }.as_bool() {
                    return Err(format!("video {} has no video track", self.url));
                }
                if self.state.paused {
                    // SAFETY: a plain call of the live engine.
                    let _ = unsafe { self.engine.Pause() };
                }
                if let Some((position, true)) = self.state.startup_seek {
                    self.state.startup_seek = Some((position, false));
                    self.apply_seek(position);
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Sends the engine's frame, if a new one is due.
    fn tick(&mut self) -> Result<(), String> {
        let mut pts = 0;
        // Pump the frame-server clock even while seeking so Media Foundation
        // can finish an in-flight seek; delivery stays gated on `IsSeeking()`.
        // SAFETY: a plain call of the live engine, through its vtable: the
        // wrapper reads S_FALSE (no new frame) as success too.
        let status = unsafe {
            (windows::core::Interface::vtable(&self.engine).OnVideoStreamTick)(self.engine.as_raw(), &raw mut pts)
        };
        // SEEKED and the first decoded frame can arrive in either order.
        // Only a successful tick pairs a timestamp with transferable pixels.
        if status == S_OK {
            self.state.frame_time = Some(pts as f64 / 1e7);
            self.state.due = true;
        }
        if !self.state.due || matches!(self.state.startup_seek, Some((_, true))) {
            return Ok(());
        }
        // SAFETY: a plain query of the live engine.
        if unsafe { self.engine.IsSeeking() }.as_bool() {
            return Ok(());
        }
        if self.state.paused {
            // A paused engine can finish a seek without queuing a frame.
            // In that case run it just until the first frame is ready.
            // SAFETY: plain calls of the live engine.
            unsafe {
                match (self.state.frame_time, self.engine.IsPaused().as_bool()) {
                    (None, true) => self.engine.Play().map_err(|error| format!("starting a paused seek: {error}"))?,
                    (Some(_), false) => self.engine.Pause().map_err(|error| format!("pausing the video: {error}"))?,
                    _ => {}
                }
            }
        }
        let Some(time) = self.state.frame_time else {
            return Ok(());
        };
        let Some(size) = self.video_size() else {
            return Ok(());
        };
        self.state.due = false;
        let pixels = if self.state.output == Output::Cpu || self.frames.gpu_frames_refused() {
            self.cpu_frame(size)?
        } else {
            match self.gpu_frame(size) {
                Ok(pixels) => pixels,
                Err(GpuFrameError::Sharing) => {
                    if self.control.is_closed() {
                        return Ok(());
                    }
                    self.cpu_frame(size)?
                }
                Err(GpuFrameError::Fatal(error)) => return Err(error),
            }
        };
        self.state.output = if matches!(pixels, VideoPixels::Gpu(_)) { Output::Gpu } else { Output::Cpu };
        self.state.startup_seek = None;
        self.frames.push(VideoFrame { size, pixels, time: Some(time) });
        Ok(())
    }

    fn video_size(&self) -> Option<Size> {
        let (mut width, mut height) = (0, 0);
        // SAFETY: a plain query.
        unsafe { self.engine.GetNativeVideoSize(Some(&raw mut width), Some(&raw mut height)) }.ok()?;
        (width > 0 && height > 0).then_some(Size::new(width, height))
    }

    /// The frame in a texture of its own, shared through a new NT handle.
    /// The renderer may read a frame's texture until it drops the frame,
    /// which tells the player nothing, so each frame has a texture of its
    /// own rather than one of a ring that the player would write again.
    fn gpu_frame(&self, size: Size) -> Result<VideoPixels, GpuFrameError> {
        let texture = self
            .texture(
                size,
                D3D11_USAGE_DEFAULT,
                D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
                D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE,
            )
            .map_err(|_| GpuFrameError::Sharing)?;
        // SAFETY: a plain call of the live texture; the frame owns the
        // handle from here.
        let handle = unsafe {
            let resource: IDXGIResource1 = texture.cast().map_err(|_| GpuFrameError::Sharing)?;
            let handle = resource
                .CreateSharedHandle(None, (DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE).0, None)
                .map_err(|_| GpuFrameError::Sharing)?;
            OwnedHandle::from_raw_handle(handle.0)
        };
        self.transfer(&texture, size).map_err(GpuFrameError::Fatal)?;
        // The frame's contract: its texture is written before it's sent.
        self.finish().map_err(GpuFrameError::Fatal)?;
        Ok(VideoPixels::gpu(GpuFrame::DxgiSharedHandle {
            handle,
            layout: PlaneLayout::Rgba,
            color: YuvColor::default(),
        }))
    }

    /// The frame's pixels in memory, as RGBA.
    fn cpu_frame(&mut self, size: Size) -> Result<VideoPixels, String> {
        let (target, staging) = match &self.cpu_textures {
            Some((made, target, staging)) if *made == size => (target.clone(), staging.clone()),
            _ => {
                let target = self.texture(
                    size,
                    D3D11_USAGE_DEFAULT,
                    D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
                    D3D11_RESOURCE_MISC_FLAG(0),
                )?;
                let staging =
                    self.texture(size, D3D11_USAGE_STAGING, D3D11_BIND_FLAG(0), D3D11_RESOURCE_MISC_FLAG(0))?;
                self.cpu_textures = Some((size, target.clone(), staging.clone()));
                (target, staging)
            }
        };
        self.transfer(&target, size)?;
        let (width, height) = (size.width as usize, size.height as usize);
        let row_bytes = width.checked_mul(4).ok_or_else(|| "video frame row size overflowed".to_owned())?;
        let total_bytes = row_bytes.checked_mul(height).ok_or_else(|| "video frame byte size overflowed".to_owned())?;
        let mut data = vec![0; total_bytes];
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        // SAFETY: plain calls of live textures; the mapping holds `height`
        // rows `RowPitch` bytes apart, of `width` BGRA pixels, until the
        // unmap.
        unsafe {
            self.context.CopyResource(&staging, &target);
            self.context
                .Map(&staging, 0, D3D11_MAP_READ, 0, Some(&raw mut mapped))
                .map_err(|error| format!("reading the frame: {error}"))?;
        }
        let row_pitch = mapped.RowPitch as usize;
        if mapped.pData.is_null()
            || row_pitch < row_bytes
            || row_pitch.checked_mul(height).is_none_or(|total| total > isize::MAX as usize)
        {
            // SAFETY: mapped above.
            unsafe { self.context.Unmap(&staging, 0) };
            return Err(format!("invalid mapped video frame row pitch ({row_pitch}) for {width}x{height}"));
        }
        // SAFETY: `mapped.pData` is non-null, `row_pitch >= row_bytes`, and
        // `row_pitch * height <= isize::MAX` for the duration of the mapping.
        unsafe {
            for (row, out) in data.chunks_exact_mut(row_bytes).enumerate() {
                let bgra = std::slice::from_raw_parts(mapped.pData.cast::<u8>().add(row * row_pitch), row_bytes);
                for (pixel, bgra) in out.as_chunks_mut::<4>().0.iter_mut().zip(bgra.as_chunks::<4>().0) {
                    // Video is opaque, so its straight RGBA is premultiplied.
                    pixel.copy_from_slice(&[bgra[2], bgra[1], bgra[0], 255]);
                }
            }
            self.context.Unmap(&staging, 0);
        }
        Ok(VideoPixels::rgba(size, data))
    }

    /// A BGRA texture of `size`.
    fn texture(
        &self,
        size: Size,
        usage: D3D11_USAGE,
        bind: D3D11_BIND_FLAG,
        misc: D3D11_RESOURCE_MISC_FLAG,
    ) -> Result<ID3D11Texture2D, String> {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: size.width,
            Height: size.height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: usage,
            BindFlags: bind.0 as u32,
            CPUAccessFlags: if usage == D3D11_USAGE_STAGING { D3D11_CPU_ACCESS_READ.0 as u32 } else { 0 },
            MiscFlags: misc.0 as u32,
        };
        let mut texture = None;
        // SAFETY: the description outlives the call, which fills `texture`.
        unsafe { self.device.CreateTexture2D(&raw const desc, None, Some(&raw mut texture)) }
            .map_err(|error| format!("a texture for the frame: {error}"))?;
        texture.ok_or_else(|| "D3D11 made no texture for the frame".to_owned())
    }

    /// Has the engine write its frame into `texture`, of `size`.
    fn transfer(&self, texture: &ID3D11Texture2D, size: Size) -> Result<(), String> {
        let rect = RECT { left: 0, top: 0, right: size.width as i32, bottom: size.height as i32 };
        let border = MFARGB { rgbBlue: 0, rgbGreen: 0, rgbRed: 0, rgbAlpha: 255 };
        // SAFETY: a plain call of the live engine and texture.
        unsafe { self.engine.TransferVideoFrame(texture, None, &raw const rect, Some(&raw const border)) }
            .map_err(|error| format!("the engine didn't write the frame: {error}"))
    }

    /// Blocks until the device has done the work sent to it, the player stops,
    /// or [`FINISH_TIMEOUT`] elapses.
    fn finish(&self) -> Result<(), String> {
        // SAFETY: plain calls of the live context and query.
        unsafe {
            self.context.End(&self.query);
            self.context.Flush();
        }
        let start = Instant::now();
        let mut polls = 0u32;
        loop {
            let mut done = BOOL(0);
            // SAFETY: `done` outlives the call, which writes it once the work completes.
            unsafe {
                self.context
                    .GetData(&self.query, Some((&raw mut done).cast()), size_of::<BOOL>() as u32, 0)
                    .map_err(|error| format!("waiting for the frame: {error}"))?;
            }
            if done.as_bool() {
                return Ok(());
            }
            if self.control.is_closed() {
                return Err("the video player stopped while waiting for a frame".to_owned());
            }
            let Some(remaining) = FINISH_TIMEOUT.checked_sub(start.elapsed()) else {
                return Err("timed out waiting for the GPU to finish writing the frame".to_owned());
            };
            if polls < FINISH_SPIN_POLLS {
                polls += 1;
                std::thread::yield_now();
            } else if self.control.wait_for_stop(remaining.min(Duration::from_millis(1))) {
                return Err("the video player stopped while waiting for a frame".to_owned());
            }
        }
    }
}

/// The COM objects that Media Foundation calls, in a module of their own for
/// the lints of the glue that `#[implement]` generates.
#[expect(
    trivial_casts,
    clippy::ref_as_ptr,
    clippy::inline_always,
    clippy::as_pointer_underscore,
    reason = "the code that #[implement] generates"
)]
mod com {
    use std::io;
    use std::mem::MaybeUninit;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{self, Sender};
    use std::thread::{JoinHandle, ThreadId};

    use mln_engine::video::{ByteRead, ByteSource};
    use mln_style::hash::HashMap;
    use parking_lot::{Condvar, Mutex};
    use windows::Win32::Foundation::{E_ABORT, E_FAIL, E_INVALIDARG, E_NOTIMPL};
    use windows::Win32::Media::MediaFoundation::{
        IMFAsyncCallback, IMFAsyncResult, IMFByteStream, IMFByteStream_Impl, IMFMediaEngineNotify,
        IMFMediaEngineNotify_Impl, MFBYTESTREAM_IS_READABLE, MFBYTESTREAM_IS_SEEKABLE,
        MFBYTESTREAM_SEEK_FLAG_CANCEL_PENDING_IO, MFBYTESTREAM_SEEK_ORIGIN, msoBegin, msoCurrent,
    };
    use windows::core::{BOOL, Error, IUnknown, Interface as _, Ref, Result, implement};

    use super::{Command, MFPLAT, MfPlat, catch_com};

    /// Sends the engine's events to the player's command channel.
    #[implement(IMFMediaEngineNotify)]
    pub(super) struct Notify {
        commands: Sender<Command>,
        attempt: usize,
    }

    impl Notify {
        pub(super) fn new(commands: Sender<Command>, attempt: usize) -> Self {
            Self { commands, attempt }
        }
    }

    impl IMFMediaEngineNotify_Impl for Notify_Impl {
        fn EventNotify(&self, event: u32, param1: usize, param2: u32) -> Result<()> {
            catch_com("IMFMediaEngineNotify::EventNotify", || {
                let _ = self.commands.send(Command::Event(self.attempt, (event, param1, param2)));
                Ok(())
            })
        }
    }

    #[derive(Default)]
    struct Cursor {
        position: u64,
        ended: bool,
        revision: u64,
    }

    impl Cursor {
        fn seek(&mut self, position: u64) {
            self.position = position;
            self.ended = false;
            self.revision = self.revision.wrapping_add(1);
        }
    }

    /// Only the last reservation may adjust the cursor on a short read.
    /// Seeking back to the same offset also invalidates that reservation.
    struct Reservation {
        offset: u64,
        revision: u64,
        read: ByteRead,
    }

    impl Reservation {
        fn fill(&self, cursor: &Mutex<Cursor>, buf: &mut [MaybeUninit<u8>]) -> io::Result<usize> {
            let count = self.read.read_full_uninit(self.offset, buf)?;
            if count < buf.len() {
                let mut cursor = cursor.lock();
                if cursor.revision == self.revision {
                    cursor.position = self.offset.saturating_add(count as u64);
                    cursor.ended = count == 0;
                }
            }
            Ok(count)
        }
    }

    struct Job {
        buffer: *mut u8,
        len: usize,
        reservation: Reservation,
        result: IMFAsyncResult,
    }

    // SAFETY: Media Foundation's async results may be used from any thread,
    // and the buffer is the caller's to keep until EndRead or Close completes.
    unsafe impl Send for Job {}

    #[derive(Default)]
    enum ReadWorker {
        #[default]
        Idle,
        Running(Sender<Job>),
        Closed,
    }

    #[derive(Default)]
    struct WorkerState {
        worker: ReadWorker,
        thread: Option<JoinHandle<()>>,
        worker_id: Option<ThreadId>,
    }

    /// Reads a [`ByteSource`] synchronously or on a worker thread for async reads.
    #[implement(IMFByteStream)]
    pub(super) struct ByteStream {
        bytes: Arc<ByteSource>,
        cursor: Arc<Mutex<Cursor>>,
        done: Arc<Mutex<HashMap<usize, u32>>>,
        closed: Arc<AtomicBool>,
        state: Mutex<WorkerState>,
        worker_exited: Arc<(Mutex<bool>, Condvar)>,
    }

    fn failed(error: &io::Error) -> Error {
        let code = if error.kind() == io::ErrorKind::Interrupted { E_ABORT } else { E_FAIL };
        Error::new(code, error.to_string())
    }

    impl ByteStream {
        pub(super) fn new(bytes: Arc<ByteSource>) -> ByteStream {
            ByteStream {
                bytes,
                cursor: Arc::default(),
                done: Arc::default(),
                closed: Arc::new(AtomicBool::new(false)),
                state: Mutex::default(),
                worker_exited: Arc::new((Mutex::new(true), Condvar::new())),
            }
        }

        fn reserve(&self, len: u32) -> Result<Reservation> {
            if self.closed.load(Ordering::Acquire) {
                return Err(Error::new(E_ABORT, "the video's stream is closed"));
            }
            let mut cursor = self.cursor.lock();
            let offset = cursor.position;
            cursor.position = cursor.position.saturating_add(u64::from(len));
            cursor.revision = cursor.revision.wrapping_add(1);
            Ok(Reservation { offset, revision: cursor.revision, read: self.bytes.begin_read() })
        }

        fn enqueue(&self, mf: &'static MfPlat, job: Job) -> Result<()> {
            let mut state = self.state.lock();
            let sender = match &state.worker {
                ReadWorker::Closed => return Err(Error::new(E_ABORT, "the video's stream is closed")),
                ReadWorker::Running(sender) => sender.clone(),
                ReadWorker::Idle => {
                    let (sender, receiver) = mpsc::channel::<Job>();
                    let (cursor, done) = (Arc::clone(&self.cursor), Arc::clone(&self.done));
                    let (closed, exited_state) = (Arc::clone(&self.closed), Arc::clone(&self.worker_exited));
                    *self.worker_exited.0.lock() = false;
                    let spawned = std::thread::Builder::new().name("mln-video-read".to_owned()).spawn(move || {
                        struct ExitGuard(Arc<(Mutex<bool>, Condvar)>);
                        impl Drop for ExitGuard {
                            fn drop(&mut self) {
                                *self.0.0.lock() = true;
                                self.0.1.notify_all();
                            }
                        }
                        let _guard = ExitGuard(exited_state);
                        for job in receiver {
                            if closed.load(Ordering::Acquire) {
                                // SAFETY: a plain call of the live result.
                                let _ = unsafe { job.result.SetStatus(E_ABORT) };
                                let _ = unsafe { (mf.invoke_callback)((&job.result).into()) };
                                continue;
                            }
                            // SAFETY: the caller keeps the buffer until EndRead or Close completes,
                            // and `MaybeUninit<u8>` allows writing into uninitialized COM memory.
                            let buffer = unsafe {
                                std::slice::from_raw_parts_mut(job.buffer.cast::<MaybeUninit<u8>>(), job.len)
                            };
                            match job.reservation.fill(&cursor, buffer) {
                                Ok(count) => {
                                    done.lock().insert(job.result.as_raw() as usize, count as u32);
                                }
                                Err(error) => {
                                    // SAFETY: a plain call of the live result.
                                    let _ = unsafe { job.result.SetStatus(failed(&error).code()) };
                                }
                            }
                            // SAFETY: as above.
                            let _ = unsafe { (mf.invoke_callback)((&job.result).into()) };
                        }
                    });
                    let thread = match spawned {
                        Ok(thread) => thread,
                        Err(error) => {
                            *self.worker_exited.0.lock() = true;
                            self.worker_exited.1.notify_all();
                            return Err(Error::new(E_FAIL, error.to_string()));
                        }
                    };
                    state.worker_id = Some(thread.thread().id());
                    state.thread = Some(thread);
                    state.worker = ReadWorker::Running(sender.clone());
                    sender
                }
            };
            sender.send(job).map_err(|_| Error::new(E_ABORT, "the video's reads ended"))
        }

        fn close_worker(&self) {
            self.closed.store(true, Ordering::Release);
            self.bytes.cancel();
            let (thread, worker_id) = {
                let mut state = self.state.lock();
                state.worker = ReadWorker::Closed;
                (state.thread.take(), state.worker_id)
            };
            let on_worker = worker_id == Some(std::thread::current().id());
            if let Some(thread) = thread {
                if !on_worker {
                    let _ = thread.join();
                }
            } else if !on_worker && worker_id.is_some() {
                let mut exited = self.worker_exited.0.lock();
                while !*exited {
                    self.worker_exited.1.wait(&mut exited);
                }
            }
        }
    }

    impl Drop for ByteStream {
        fn drop(&mut self) {
            let _ = mln_engine::exec::panic::catch(|| self.close_worker());
        }
    }

    impl IMFByteStream_Impl for ByteStream_Impl {
        fn GetCapabilities(&self) -> Result<u32> {
            catch_com("IMFByteStream::GetCapabilities", || Ok(MFBYTESTREAM_IS_READABLE | MFBYTESTREAM_IS_SEEKABLE))
        }

        fn GetLength(&self) -> Result<u64> {
            catch_com("IMFByteStream::GetLength", || {
                Ok(self.bytes.size().map_err(|error| failed(&error))?.unwrap_or(u64::MAX))
            })
        }

        fn SetLength(&self, _length: u64) -> Result<()> {
            catch_com("IMFByteStream::SetLength", || Err(E_NOTIMPL.into()))
        }

        fn GetCurrentPosition(&self) -> Result<u64> {
            catch_com("IMFByteStream::GetCurrentPosition", || Ok(self.cursor.lock().position))
        }

        fn SetCurrentPosition(&self, position: u64) -> Result<()> {
            catch_com("IMFByteStream::SetCurrentPosition", || {
                self.cursor.lock().seek(position);
                Ok(())
            })
        }

        fn IsEndOfStream(&self) -> Result<BOOL> {
            catch_com("IMFByteStream::IsEndOfStream", || {
                let size = self.bytes.size();
                let cursor = self.cursor.lock();
                let ended = match size {
                    Ok(Some(size)) => cursor.position >= size,
                    _ => cursor.ended,
                };
                Ok(ended.into())
            })
        }

        fn Read(&self, buffer: *mut u8, len: u32, read: *mut u32) -> Result<()> {
            catch_com("IMFByteStream::Read", || {
                if buffer.is_null() || read.is_null() {
                    return Err(E_INVALIDARG.into());
                }
                let reservation = self.reserve(len)?;
                // SAFETY: the caller passes a buffer of `len` bytes, which may be
                // uninitialized; `MaybeUninit<u8>` avoids creating `&mut [u8]` over it.
                let slice = unsafe { std::slice::from_raw_parts_mut(buffer.cast::<MaybeUninit<u8>>(), len as usize) };
                let count = reservation.fill(&self.cursor, slice).map_err(|error| failed(&error))?;
                // SAFETY: the caller passes a place for the count.
                unsafe { *read = count as u32 };
                Ok(())
            })
        }

        fn BeginRead(
            &self,
            buffer: *mut u8,
            len: u32,
            callback: Ref<'_, IMFAsyncCallback>,
            state: Ref<'_, IUnknown>,
        ) -> Result<()> {
            catch_com("IMFByteStream::BeginRead", || {
                if buffer.is_null() || callback.is_none() {
                    return Err(E_INVALIDARG.into());
                }
                if self.closed.load(Ordering::Acquire) {
                    return Err(Error::new(E_ABORT, "the video's stream is closed"));
                }
                let mf = MFPLAT.as_ref().map_err(|_| E_FAIL)?;
                let mut result = None;
                // SAFETY: the result holds the callback and state.
                unsafe { (mf.create_async_result)(Ref::default(), callback, state, &raw mut result) }.ok()?;
                let result = result.ok_or(E_FAIL)?;
                let reservation = self.reserve(len)?;
                self.enqueue(mf, Job { buffer, len: len as usize, reservation, result })
            })
        }

        fn EndRead(&self, result: Ref<'_, IMFAsyncResult>) -> Result<u32> {
            catch_com("IMFByteStream::EndRead", || {
                let result = result.ok()?;
                // SAFETY: a plain query of the live result.
                unsafe { result.GetStatus() }?;
                Ok(self.done.lock().remove(&(result.as_raw() as usize)).unwrap_or(0))
            })
        }

        fn Write(&self, _buffer: *const u8, _len: u32) -> Result<u32> {
            catch_com("IMFByteStream::Write", || Err(E_NOTIMPL.into()))
        }

        fn BeginWrite(
            &self,
            _buffer: *const u8,
            _len: u32,
            _callback: Ref<'_, IMFAsyncCallback>,
            _state: Ref<'_, IUnknown>,
        ) -> Result<()> {
            catch_com("IMFByteStream::BeginWrite", || Err(E_NOTIMPL.into()))
        }

        fn EndWrite(&self, _result: Ref<'_, IMFAsyncResult>) -> Result<u32> {
            catch_com("IMFByteStream::EndWrite", || Err(E_NOTIMPL.into()))
        }

        fn Seek(&self, origin: MFBYTESTREAM_SEEK_ORIGIN, offset: i64, flags: u32) -> Result<u64> {
            catch_com("IMFByteStream::Seek", || {
                let mut cursor = self.cursor.lock();
                let base = if origin == msoBegin {
                    0
                } else if origin == msoCurrent {
                    cursor.position
                } else {
                    return Err(E_INVALIDARG.into());
                };
                let position = base.checked_add_signed(offset).ok_or_else(|| Error::from(E_INVALIDARG))?;
                if flags & MFBYTESTREAM_SEEK_FLAG_CANCEL_PENDING_IO != 0 {
                    self.bytes.cancel_pending();
                }
                cursor.seek(position);
                Ok(position)
            })
        }

        fn Flush(&self) -> Result<()> {
            catch_com("IMFByteStream::Flush", || Ok(()))
        }

        fn Close(&self) -> Result<()> {
            catch_com("IMFByteStream::Close", || {
                self.close_worker();
                Ok(())
            })
        }
    }

    #[test]
    fn a_late_short_read_cannot_rewind_a_seek_to_the_reserved_end() {
        use mln_engine::storage::{FileSource, Resource, Responder, Response};

        struct ShortFile;
        impl FileSource for ShortFile {
            fn load(&self, _: &Resource, responder: Responder) {
                responder.send(Response::ok(Arc::new(vec![1])));
            }

            fn can_request(&self, _: &Resource) -> bool {
                true
            }
        }

        let stream = ByteStream::new(Arc::new(ByteSource::new(Arc::new(ShortFile), "https://video")));
        let read = stream.reserve(64).unwrap();
        stream.cursor.lock().seek(64);
        assert_eq!(read.fill(&stream.cursor, &mut [MaybeUninit::uninit(); 64]).unwrap(), 1);
        assert_eq!(stream.cursor.lock().position, 64);
    }

    #[cfg(test)]
    #[implement(IMFAsyncCallback)]
    pub(super) struct TestCallback(pub(super) Mutex<Option<mpsc::SyncSender<windows::core::HRESULT>>>);

    #[cfg(test)]
    impl windows::Win32::Media::MediaFoundation::IMFAsyncCallback_Impl for TestCallback_Impl {
        fn GetParameters(&self, _flags: *mut u32, _queue: *mut u32) -> Result<()> {
            Err(E_NOTIMPL.into())
        }

        fn Invoke(&self, result: Ref<'_, IMFAsyncResult>) -> Result<()> {
            catch_com("IMFAsyncCallback::Invoke", || {
                // SAFETY: the callback holds the result for this call.
                let status = result.as_ref().map_or(E_FAIL, |result| match unsafe { result.GetStatus() } {
                    Ok(()) => windows::Win32::Foundation::S_OK,
                    Err(error) => error.code(),
                });
                let tx = self.0.lock().take();
                if let Some(tx) = tx {
                    let _ = tx.try_send(status);
                }
                Ok(())
            })
        }
    }
}

use com::Notify;

#[cfg(test)]
mod tests {
    use mln_engine::storage::{Resource, Responder};

    use super::*;

    #[test]
    fn source_url_hint_strips_query_and_fragment() {
        for url in [
            "https://example.com/clip.mp4",
            "https://example.com/clip.mp4?token=abc",
            "https://example.com/clip.mp4#t=1",
            "https://example.com/clip.mp4?token=abc#t=1",
            "https://example.com/clip.mp4#frag?ignored",
        ] {
            assert_eq!(source_url_hint(url), "https://example.com/clip.mp4");
        }
    }

    #[test]
    fn catch_com_turns_panic_into_e_fail() {
        let error = catch_com::<()>("test", || panic!("boom")).expect_err("panic becomes HRESULT");
        assert_eq!(error.code(), E_FAIL);
    }

    #[test]
    fn seek_cancels_pending_reads_and_only_close_rejects_new_reads() {
        use windows::Win32::Foundation::E_ABORT;
        use windows::Win32::Media::MediaFoundation::{MFBYTESTREAM_SEEK_FLAG_CANCEL_PENDING_IO, msoBegin};

        struct Stalled(Sender<Responder>);
        impl FileSource for Stalled {
            fn load(&self, _resource: &Resource, responder: Responder) {
                self.0.send(responder).unwrap();
            }

            fn can_request(&self, _resource: &Resource) -> bool {
                true
            }
        }

        let mf = MFPLAT.as_ref().expect("mfplat.dll");
        // SAFETY: balanced with CoUninitialize / MFShutdown below.
        let com_inited = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.is_ok();
        unsafe { (mf.startup)(MF_VERSION, MFSTARTUP_LITE) }.ok().expect("Media Foundation");
        let (started_tx, started_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::sync_channel(1);
        let source: Arc<dyn FileSource> = Arc::new(Stalled(started_tx));
        let bytes = Arc::new(ByteSource::new(source, "https://example.com/stalled.mp4".to_owned()));
        let stream: IMFByteStream = com::ByteStream::new(bytes).into();
        let callback: IMFAsyncCallback = com::TestCallback(Mutex::new(Some(done_tx))).into();
        let mut buffer = [0u8; 64];
        assert!(unsafe { stream.BeginRead(&mut buffer, None, None) }.is_err());
        // SAFETY: `buffer` stays alive until `Close` joins the reader thread.
        unsafe { stream.BeginRead(&mut buffer, &callback, None) }.expect("BeginRead");
        let pending = started_rx.recv().expect("read started");
        // SAFETY: the original buffer stays live until the aborted read completes.
        let position = unsafe { stream.Seek(msoBegin, 64, MFBYTESTREAM_SEEK_FLAG_CANCEL_PENDING_IO) }.unwrap();
        assert_eq!(position, 64);
        assert_eq!(done_rx.recv().unwrap(), E_ABORT);
        assert!(pending.is_cancelled());
        assert_eq!(unsafe { stream.GetCurrentPosition() }.unwrap(), 64);

        let (done_tx, done_rx) = mpsc::sync_channel(1);
        let callback: IMFAsyncCallback = com::TestCallback(Mutex::new(Some(done_tx))).into();
        unsafe { stream.BeginRead(&mut buffer, &callback, None) }.expect("read after seek");
        let _pending = started_rx.recv().unwrap();

        // SAFETY: closes the stream and joins `mln-video-read`.
        unsafe { stream.Close() }.expect("Close");
        assert_eq!(done_rx.recv().expect("callback invoked"), E_ABORT);

        let mut read = 0u32;
        assert!(unsafe { stream.Read(&mut buffer, &raw mut read) }.is_err());
        assert!(unsafe { stream.BeginRead(&mut buffer, &callback, None) }.is_err());

        drop(stream);
        unsafe { (mf.shutdown)() }.ok().expect("MFShutdown");
        if com_inited {
            unsafe { CoUninitialize() };
        }
    }
}
