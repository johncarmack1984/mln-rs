//! The browser's players: the page's `<video>` elements, which a host opens
//! for the map through a JS object, a [`VideoHost`].
//!
//! The map may run in a Web Worker, which has no `<video>`, so the host
//! plays the videos where it can (the page's thread) and hands the map each
//! frame as an `ImageBitmap`, which the backends copy on the GPU. The
//! `<video>` loads the video itself, at the URLs after the map's resource
//! transform: the map's header rules, resource provider, offline packs and
//! cache don't apply to video in the browser.

use std::rc::Rc;
use std::time::Duration;

use mln_engine::video::{FrameSink, OpenRequest, VideoFrame, VideoPixels, VideoPlayer, VideoPlayers, WebImage};
use mln_gfx::Size;
use parking_lot::Mutex;
use wasm_bindgen::prelude::*;

use super::urls::{Transformed, transform_urls};

#[wasm_bindgen(typescript_custom_section)]
const VIDEO_HOST: &str = r#"
/**
 * Plays the videos of a map's video sources, for the map's WebPlayers:
 * where the page's `<video>` elements are, which may be another thread than
 * the map's.
 */
export interface VideoHost {
  /**
   * Opens the video at the first of `urls` that plays, and plays it from
   * its start, muted and looping. `onFrame` takes each new frame that the
   * video shows, and the frame there after a seek, even while paused: a
   * premultiplied ImageBitmap (create with `{ premultiplyAlpha: "premultiply" }`)
   * that the callee closes, and its time in seconds from the video's start.
   * `onError` takes why the video can't play, such as none of its URLs
   * playing; nothing comes after it. Neither runs after `close()`.
   */
  open(
    urls: string[],
    onFrame: (frame: ImageBitmap, time: number) => void,
    onError: (message: string) => void,
  ): VideoHandle;
}

/** An open video of a VideoHost. */
export interface VideoHandle {
  play(): void;
  pause(): void;
  /** Moves to `seconds` from the start, and sends the frame there. */
  seek(seconds: number): void;
  /** Stops the video and lets go of it. */
  close(): void;
}
"#;

#[wasm_bindgen]
extern "C" {
    /// The JS object that opens a map's videos (the `VideoHost` of
    /// wasm-bindgen's TypeScript declarations).
    #[wasm_bindgen(typescript_type = "VideoHost")]
    #[derive(Clone, Debug)]
    pub type VideoHost;

    #[wasm_bindgen(method, catch)]
    fn open(
        this: &VideoHost,
        urls: js_sys::Array,
        on_frame: &js_sys::Function,
        on_error: &js_sys::Function,
    ) -> Result<VideoHandle, JsValue>;

    /// An open video of a [`VideoHost`].
    #[wasm_bindgen(typescript_type = "VideoHandle")]
    #[derive(Clone, Debug)]
    type VideoHandle;

    #[wasm_bindgen(method, catch)]
    fn play(this: &VideoHandle) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch)]
    fn pause(this: &VideoHandle) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch)]
    fn seek(this: &VideoHandle, seconds: f64) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch)]
    fn close(this: &VideoHandle) -> Result<(), JsValue>;
}

/// A JS value, or what holds one, that the map's thread made, which the
/// engine's `Send` callbacks and players carry.
struct OnMapThread<T>(T);

impl<T> OnMapThread<T> {
    /// The value. A closure that calls this takes the whole wrapper, where
    /// one that names its field would take only the field.
    fn get(&self) -> &T {
        &self.0
    }
}

// SAFETY: without shared memory (the `atomics` target feature), a wasm
// module has one thread, so the value never leaves the thread that made it.
#[cfg(not(target_feature = "atomics"))]
#[expect(unsafe_code, reason = "JS values are single-threaded")]
unsafe impl<T> Send for OnMapThread<T> {}
// SAFETY: as for `Send`.
#[cfg(not(target_feature = "atomics"))]
#[expect(unsafe_code, reason = "JS values are single-threaded")]
unsafe impl<T> Sync for OnMapThread<T> {}

/// The players of a browser host, which opens each video with its
/// [`VideoHost`]. A map takes them as its runtime's map options'
/// `video_players`.
pub struct WebPlayers {
    host: OnMapThread<VideoHost>,
}

impl WebPlayers {
    #[must_use]
    pub fn new(host: VideoHost) -> WebPlayers {
        WebPlayers { host: OnMapThread(host) }
    }
}

impl std::fmt::Debug for WebPlayers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WebPlayers").finish_non_exhaustive()
    }
}

impl VideoPlayers for WebPlayers {
    /// Opens the video once the request's resource transform rewrote its
    /// URLs, or at once without one.
    fn open(&self, request: OpenRequest) -> Result<Box<dyn VideoPlayer>, String> {
        let player = Rc::new(Player {
            host: self.host.get().clone(),
            frames: request.frames,
            state: Mutex::new(State::Waiting { paused: false, seek: None }),
            last_bitmap: Mutex::new(None),
            readback: Mutex::new(None),
        });
        let refused = OnMapThread(Rc::downgrade(&player));
        player.frames.on_gpu_frames_refused(move |sink| {
            if let Some(player) = refused.get().upgrade() {
                player.convert_retained(&sink);
            }
        });
        let waiting = OnMapThread(Rc::downgrade(&player));
        transform_urls(request.urls, request.url_transform.as_ref(), move |urls| {
            if let Some(player) = waiting.get().upgrade() {
                player.start(urls);
            }
        });
        Ok(Box::new(WebPlayer(player)))
    }
}

/// A video of a [`VideoHost`], which closes when it drops.
struct WebPlayer(Rc<Player>);

struct Player {
    host: VideoHost,
    frames: FrameSink,
    state: Mutex<State>,
    /// The last pushed browser bitmap and its timestamp, retained until GPU
    /// frames are refused so a paused video can convert it without seeking.
    last_bitmap: Mutex<Option<(WebImage, Option<f64>)>>,
    /// Reused offscreen canvas for CPU readback when GPU bitmaps are refused.
    readback: Mutex<Option<(web_sys::OffscreenCanvas, web_sys::OffscreenCanvasRenderingContext2d)>>,
}

#[derive(Clone, Copy)]
enum Control {
    Play,
    Pause,
    Seek(f64),
}

enum State {
    /// The URLs are on their way through the resource transform; the seek
    /// so far applies once the video opens.
    Waiting { paused: bool, seek: Option<f64> },
    Open {
        handle: VideoHandle,
        /// What the handle calls back, which lives while it's open.
        _on_frame: Closure<dyn FnMut(JsValue, f64)>,
        _on_error: Closure<dyn FnMut(String)>,
    },
    /// It failed to open, or it was closed.
    Closed,
}

impl Player {
    fn start(self: Rc<Self>, urls: Transformed) {
        let urls = match urls {
            Ok(urls) if !urls.is_empty() => urls,
            Ok(_) => return self.fail("the video source has no URLs".to_owned()),
            Err(message) => return self.fail(message),
        };
        let player = Rc::downgrade(&self);
        let on_frame = Closure::<dyn FnMut(JsValue, f64)>::new(move |image: JsValue, time: f64| {
            // A frame that comes too late closes as it drops.
            let Ok(bitmap) = image.dyn_into::<web_sys::ImageBitmap>() else { return };
            let image = WebImage::new(bitmap);
            if let Some(player) = player.upgrade() {
                let time = time.is_finite().then_some(time);
                let size = Size::new(image.width(), image.height());
                let pixels = if player.frames.gpu_frames_refused() {
                    let dropped = player.last_bitmap.lock().take();
                    drop(dropped);
                    let Some(data) = image.bitmap().and_then(|bitmap| player.read_pixels(&bitmap, size)) else {
                        return player.frames.fail("could not read the video frame into memory");
                    };
                    VideoPixels::rgba(size, data)
                } else {
                    let previous = player.last_bitmap.lock().replace((image.clone(), time));
                    drop(previous);
                    VideoPixels::Bitmap(image)
                };
                player.frames.push(VideoFrame { size, pixels, time });
            }
        });
        let frames = self.frames.clone();
        let on_error = Closure::<dyn FnMut(String)>::new(move |message: String| frames.fail(message));
        let array = urls.iter().map(|url| JsValue::from_str(url)).collect::<js_sys::Array>();
        let opened = self.host.open(array, on_frame.as_ref().unchecked_ref(), on_error.as_ref().unchecked_ref());
        let handle = match opened {
            Ok(handle) => handle,
            Err(error) => return self.fail(format!("the page couldn't open the video: {}", message(&error))),
        };
        let mut state = self.state.lock();
        let State::Waiting { paused, seek } = *state else {
            drop(state);
            let _ = handle.close();
            return;
        };
        *state = State::Open { handle, _on_frame: on_frame, _on_error: on_error };
        drop(state);
        if paused {
            self.control(Control::Pause);
        }
        if let Some(seconds) = seek {
            self.control(Control::Seek(seconds));
        }
    }

    fn close(&self) {
        let state = std::mem::replace(&mut *self.state.lock(), State::Closed);
        if let State::Open { handle, .. } = &state {
            let _ = handle.close();
        }
        let dropped = self.last_bitmap.lock().take();
        drop(dropped);
    }

    fn fail(&self, message: String) {
        self.close();
        self.frames.fail(message);
    }

    fn control(&self, control: Control) {
        // The host can call back into the player during a command.
        let handle = match &mut *self.state.lock() {
            State::Waiting { paused, seek } => {
                match control {
                    Control::Play => *paused = false,
                    Control::Pause => *paused = true,
                    Control::Seek(seconds) => *seek = Some(seconds),
                }
                return;
            }
            State::Open { handle, .. } => handle.clone(),
            State::Closed => return,
        };
        let result = match control {
            Control::Play => handle.play(),
            Control::Pause => handle.pause(),
            Control::Seek(seconds) => handle.seek(seconds),
        };
        if let Err(error) = result {
            self.fail(format!("the page couldn't control the video: {}", message(&error)));
        }
    }

    /// Converts the retained bitmap directly into CPU RGBA when a renderer
    /// refuses browser bitmaps, without issuing another seek.
    fn convert_retained(&self, sink: &FrameSink) {
        let Some((image, time)) = self.last_bitmap.lock().take() else {
            return;
        };
        let size = Size::new(image.width(), image.height());
        let Some(data) = image.bitmap().and_then(|bitmap| self.read_pixels(&bitmap, size)) else {
            return sink.fail("could not read the video frame into memory");
        };
        sink.push(VideoFrame { size, pixels: VideoPixels::rgba(size, data), time });
    }

    /// The premultiplied RGBA pixels of a `size` `ImageBitmap`, drawn on a
    /// reused canvas.
    fn read_pixels(&self, bitmap: &web_sys::ImageBitmap, size: Size) -> Option<Vec<u8>> {
        if size.is_empty() {
            return None;
        }
        let mut slot = self.readback.lock();
        let (canvas, context) = if let Some(pair) = slot.as_mut() {
            pair
        } else {
            let canvas = web_sys::OffscreenCanvas::new(size.width, size.height).ok()?;
            let context =
                canvas.get_context("2d").ok()??.dyn_into::<web_sys::OffscreenCanvasRenderingContext2d>().ok()?;
            slot.insert((canvas, context))
        };
        if canvas.width() != size.width {
            canvas.set_width(size.width);
        }
        if canvas.height() != size.height {
            canvas.set_height(size.height);
        }
        context.clear_rect(0.0, 0.0, f64::from(size.width), f64::from(size.height));
        context.draw_image_with_image_bitmap(bitmap, 0.0, 0.0).ok()?;
        let mut data = context.get_image_data(0.0, 0.0, f64::from(size.width), f64::from(size.height)).ok()?.data().0;
        premultiply_rgba(&mut data);
        Some(data)
    }
}

/// Premultiplies straight RGBA8 pixels in place using rounded integer division.
fn premultiply_rgba(data: &mut [u8]) {
    for px in data.as_chunks_mut::<4>().0 {
        let a = u32::from(px[3]);
        if a < 255 {
            px[0] = ((u32::from(px[0]) * a + 127) / 255) as u8;
            px[1] = ((u32::from(px[1]) * a + 127) / 255) as u8;
            px[2] = ((u32::from(px[2]) * a + 127) / 255) as u8;
        }
    }
}

impl VideoPlayer for WebPlayer {
    fn play(&mut self) {
        self.0.control(Control::Play);
    }

    fn pause(&mut self) {
        self.0.control(Control::Pause);
    }

    fn seek(&mut self, position: Duration) {
        self.0.control(Control::Seek(position.as_secs_f64()));
    }
}

impl Drop for WebPlayer {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// The message of a JS error, or the value as JS prints it.
fn message(error: &JsValue) -> String {
    error
        .dyn_ref::<js_sys::Error>()
        .map(|error| String::from(error.message()))
        .or_else(|| error.as_string())
        .unwrap_or_else(|| format!("{error:?}"))
}

/// The players of a browser host that gave none: each video fails to open,
/// saying how to give them.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Unsupplied;

impl VideoPlayers for Unsupplied {
    fn open(&self, _request: OpenRequest) -> Result<Box<dyn VideoPlayer>, String> {
        Err("in the browser, the host supplies the video players, as WebPlayers".to_owned())
    }
}
