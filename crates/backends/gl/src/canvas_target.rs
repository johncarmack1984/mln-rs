// The target of a browser canvas: a WebGL2 context, which is OpenGL ES 3.0,
// on an OffscreenCanvas or an HTMLCanvasElement.
//
// The context belongs to the canvas and is always current, and the browser
// presents the canvas after the task that drew into it, so there is nothing
// to activate or swap.

use std::cell::Cell;

use mln_gfx::frame::{FrameImage, FrameTarget, Handoff};
use mln_gfx::gpu::{Gpu as _, Wait};
use mln_gfx::{Error, PowerPreference, Size};
use wasm_bindgen::closure::Closure;
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    AddEventListenerOptions, Event, EventTarget, HtmlCanvasElement, OffscreenCanvas, WebGl2RenderingContext,
    WebGlContextAttributes, WebGlPowerPreference,
};

use crate::frame_image::{FrameImports, clamp_size_to_limits, default_framebuffer};
use crate::gpu::GlGpu;
use crate::renderer_backend::{PlatformContext, RendererBackend};

/// The canvas's context, which is always current. The backends on it, one
/// for each session that presents to the canvas, take turns in it: the
/// context holds the number of the backend that used it last, and a backend
/// that finds another's there has lost the GL state it cached.
struct CanvasContext {
    webgl2: WebGl2RenderingContext,
    /// The backend's number, which no other backend on its thread has.
    user: u32,
}

/// The property of a context that holds the number of the backend that used
/// the context last.
const LAST_USER: &str = "mlnLastUser";

/// The property of a canvas that holds how many times the browser has lost
/// its context, once [`watch_for_loss`] counts them.
const LOSSES: &str = "mlnLosses";

/// The property of a canvas that says whether its loss listener lets the
/// browser restore its context.
const RESTORES: &str = "mlnRestores";

/// The property of a canvas that holds the WebGL2 context that
/// [`open_webgl2_context`] made on it.
const MADE_CONTEXT: &str = "mlnWebGl2";

impl CanvasContext {
    fn new(webgl2: WebGl2RenderingContext) -> CanvasContext {
        thread_local! {
            static USERS: Cell<u32> = const { Cell::new(0) };
        }
        let user = USERS.with(|users| {
            users.set(users.get() + 1);
            users.get()
        });
        CanvasContext { webgl2, user }
    }
}

impl PlatformContext for CanvasContext {
    fn make_current(&mut self) {}
    fn done_current(&mut self) {}

    fn take_state_lost(&mut self) -> bool {
        let key = JsValue::from_str(LAST_USER);
        let user = JsValue::from(self.user);
        if js_sys::Reflect::get(&self.webgl2, &key).is_ok_and(|last| last == user) {
            return false;
        }
        let _ = js_sys::Reflect::set(&self.webgl2, &key, &user);
        true
    }
}

/// An owned offscreen canvas backing a headless WebGL2 context, which releases
/// its browser WebGL context slot on drop.
pub(crate) struct OffscreenCanvasContext {
    #[expect(dead_code, reason = "keeps the OffscreenCanvas alive for the lifetime of its WebGL2 context")]
    canvas: OffscreenCanvas,
    context: CanvasContext,
}

impl PlatformContext for OffscreenCanvasContext {
    fn make_current(&mut self) {}
    fn done_current(&mut self) {}

    fn take_state_lost(&mut self) -> bool {
        self.context.take_state_lost()
    }
}

impl Drop for OffscreenCanvasContext {
    fn drop(&mut self) {
        if let Ok(Some(ext)) = self.context.webgl2.get_extension("WEBGL_lose_context")
            && let Ok(lose) = js_sys::Reflect::get(&ext, &JsValue::from_str("loseContext"))
            && let Ok(func) = lose.dyn_into::<js_sys::Function>()
        {
            let _ = func.call0(&ext);
        }
    }
}

/// Opens a WebGL2 context on `canvas` with premultiplied RGBA and depth/stencil
/// support, on the GPU that `power_preference` asks the browser for, and
/// requests `EXT_color_buffer_float`.
pub(crate) fn open_webgl2_context(
    canvas: &WebCanvas,
    power_preference: PowerPreference,
) -> Result<WebGl2RenderingContext, Error> {
    let attributes = WebGlContextAttributes::new();
    attributes.set_power_preference(match power_preference {
        PowerPreference::Default => WebGlPowerPreference::Default,
        PowerPreference::LowPower => WebGlPowerPreference::LowPower,
        PowerPreference::HighPerformance => WebGlPowerPreference::HighPerformance,
    });
    attributes.set_alpha(true);
    attributes.set_premultiplied_alpha(true);
    attributes.set_antialias(false);
    attributes.set_depth(true);
    attributes.set_stencil(true);
    let webgl2 = canvas
        .context(&attributes)
        .map_err(|error| Error::failed(format!("{error:?}")))?
        .and_then(|context| context.dyn_into::<WebGl2RenderingContext>().ok())
        .ok_or_else(|| Error::unsupported("the canvas has no WebGL2 context"))?;
    check_not_lost(&webgl2)?;
    watch_for_loss(&webgl2, true);
    let _ = js_sys::Reflect::set(canvas.as_js_value(), &JsValue::from_str(MADE_CONTEXT), &webgl2);
    // WebGL2 renders into float textures once this is asked for (the
    // heatmap's half-float one).
    let _ = webgl2.get_extension("EXT_color_buffer_float");
    Ok(webgl2)
}

/// Counts the browser's losses of `webgl2`, from now on, for [`losses`].
/// When `restore`, also lets the browser restore the context after a loss,
/// which it doesn't unless a `webglcontextlost` listener prevents the
/// event's default; once one call asks for that, the context is restored
/// from then on. The canvas holds the count and the listener, which holds
/// nothing, so neither keeps the canvas alive.
pub(crate) fn watch_for_loss(webgl2: &WebGl2RenderingContext, restore: bool) {
    let Some(canvas) = webgl2.canvas().and_then(|canvas| canvas.dyn_into::<EventTarget>().ok()) else {
        return;
    };
    if restore {
        let _ = js_sys::Reflect::set(&canvas, &JsValue::from_str(RESTORES), &JsValue::TRUE);
    }
    if !count(&canvas).is_undefined() {
        return;
    }
    let _ = js_sys::Reflect::set(&canvas, &JsValue::from_str(LOSSES), &JsValue::from(0));
    let listener = Closure::<dyn FnMut(Event)>::new(|event: Event| {
        let Some(canvas) = event.current_target() else { return };
        if js_sys::Reflect::get(&canvas, &JsValue::from_str(RESTORES)).is_ok_and(|restores| restores.is_truthy()) {
            event.prevent_default();
        }
        let losses = count(&canvas).as_f64().unwrap_or(0.0);
        let _ = js_sys::Reflect::set(&canvas, &JsValue::from_str(LOSSES), &JsValue::from(losses + 1.0));
    });
    let _ = canvas.add_event_listener_with_callback("webglcontextlost", listener.as_ref().unchecked_ref());
    // The canvas keeps the listener for as long as it lasts.
    listener.forget();
}

/// The loss count on `canvas`, undefined until [`watch_for_loss`] counts.
fn count(canvas: &JsValue) -> JsValue {
    js_sys::Reflect::get(canvas, &JsValue::from_str(LOSSES)).unwrap_or(JsValue::UNDEFINED)
}

/// How many times the browser has lost `webgl2` since [`watch_for_loss`]
/// began to count.
pub(crate) fn losses(webgl2: &WebGl2RenderingContext) -> u32 {
    webgl2.canvas().and_then(|canvas| count(&canvas).as_f64()).map_or(0, |losses| losses as u32)
}

/// Resolves once the browser restores the WebGL2 context that a
/// [`CanvasTarget`] made on `canvas`, when that context is lost; `None` when
/// the canvas has no lost context of the library's. A new backend on the
/// canvas waits for it: until then, the browser hands back the lost context.
/// It may never resolve, when the browser won't restore the context.
#[must_use]
pub fn context_restored(canvas: &JsValue) -> Option<js_sys::Promise> {
    let webgl2 = js_sys::Reflect::get(canvas, &JsValue::from_str(MADE_CONTEXT))
        .ok()?
        .dyn_into::<WebGl2RenderingContext>()
        .ok()?;
    if !webgl2.is_context_lost() {
        return None;
    }
    let target = canvas.dyn_ref::<EventTarget>()?.clone();
    Some(js_sys::Promise::new(&mut |resolve, _reject| {
        let options = AddEventListenerOptions::new();
        options.set_once(true);
        let _ = target.add_event_listener_with_callback_and_add_event_listener_options(
            "webglcontextrestored",
            &resolve,
            &options,
        );
    }))
}

/// Fails with [`ErrorKind::Failed`](mln_gfx::ErrorKind) when `webgl2` is
/// lost, such as a context that a canvas hands back after its GPU process
/// crashed, whose parameters a backend can't read.
pub(crate) fn check_not_lost(webgl2: &WebGl2RenderingContext) -> Result<(), Error> {
    if webgl2.is_context_lost() {
        return Err(Error::failed("the WebGL2 context is lost"));
    }
    Ok(())
}

/// Creates a headless WebGL2 backend backed by a 1x1 `OffscreenCanvas`, for
/// offscreen FBO rendering and pixel readback.
pub(crate) fn offscreen_webgl2_backend(power_preference: PowerPreference) -> Result<RendererBackend, Error> {
    let canvas = OffscreenCanvas::new(1, 1).map_err(|error| Error::failed(format!("{error:?}")))?;
    let webgl2 = open_webgl2_context(&WebCanvas::Offscreen(canvas.clone()), power_preference)?;
    Ok(RendererBackend::from_parts(
        webgl2.clone(),
        Box::new(OffscreenCanvasContext { canvas, context: CanvasContext::new(webgl2) }),
    ))
}

/// A canvas that a [`CanvasTarget`] draws into.
#[derive(Clone, Debug)]
pub enum WebCanvas {
    /// A canvas off the page, such as one that the page transferred to a Web
    /// Worker.
    Offscreen(OffscreenCanvas),
    /// A canvas element of the page.
    Element(HtmlCanvasElement),
}

impl From<OffscreenCanvas> for WebCanvas {
    fn from(canvas: OffscreenCanvas) -> WebCanvas {
        WebCanvas::Offscreen(canvas)
    }
}

impl From<HtmlCanvasElement> for WebCanvas {
    fn from(canvas: HtmlCanvasElement) -> WebCanvas {
        WebCanvas::Element(canvas)
    }
}

impl WebCanvas {
    fn set_size(&self, size: Size) {
        match self {
            WebCanvas::Offscreen(canvas) => {
                canvas.set_width(size.width);
                canvas.set_height(size.height);
            }
            WebCanvas::Element(canvas) => {
                canvas.set_width(size.width);
                canvas.set_height(size.height);
            }
        }
    }

    fn as_js_value(&self) -> &JsValue {
        match self {
            WebCanvas::Offscreen(canvas) => canvas.as_ref(),
            WebCanvas::Element(canvas) => canvas.as_ref(),
        }
    }

    fn context(&self, attributes: &WebGlContextAttributes) -> Result<Option<js_sys::Object>, JsValue> {
        match self {
            WebCanvas::Offscreen(canvas) => canvas.get_context_with_context_options("webgl2", attributes),
            WebCanvas::Element(canvas) => canvas.get_context_with_context_options("webgl2", attributes),
        }
    }
}

/// Whether the browser preserves `webgl2`'s drawing buffer (including depth and
/// stencil) between frames for the host to read or draw against.
fn preserves_drawing_buffer(webgl2: &WebGl2RenderingContext) -> bool {
    webgl2.get_context_attributes().and_then(|attrs| attrs.get_preserve_drawing_buffer()).unwrap_or(false)
}

/// The maximum drawing buffer width and height `webgl2` reports, bounded by
/// both `MAX_TEXTURE_SIZE` and `MAX_VIEWPORT_DIMS`.
fn max_drawing_buffer_dims(webgl2: &WebGl2RenderingContext) -> (u32, u32) {
    let max_tex = webgl2
        .get_parameter(WebGl2RenderingContext::MAX_TEXTURE_SIZE)
        .ok()
        .and_then(|value| value.as_f64())
        .filter(|&value| value.is_finite() && value >= 1.0)
        .map(|value| value.min(f64::from(u32::MAX)) as u32);
    let max_viewport = webgl2
        .get_parameter(WebGl2RenderingContext::MAX_VIEWPORT_DIMS)
        .ok()
        .and_then(|value| value.dyn_into::<js_sys::Int32Array>().ok())
        .filter(|array| array.length() >= 2)
        .and_then(|array| {
            let width = u32::try_from(array.get_index(0)).ok().filter(|&v| v > 0)?;
            let height = u32::try_from(array.get_index(1)).ok().filter(|&v| v > 0)?;
            Some((width, height))
        });
    match (max_tex, max_viewport) {
        (Some(tex), Some((vw, vh))) => (tex.min(vw), tex.min(vh)),
        (Some(tex), None) => (tex, tex),
        (None, Some(viewport)) => viewport,
        (None, None) => (u32::MAX, u32::MAX),
    }
}

/// The actual size of `webgl2`'s drawing buffer, or `None` when either
/// dimension is zero or negative (for example, a 0-sized canvas or a lost
/// context).
fn drawing_buffer_size(webgl2: &WebGl2RenderingContext) -> Option<Size> {
    let width = u32::try_from(webgl2.drawing_buffer_width()).ok().filter(|&w| w > 0)?;
    let height = u32::try_from(webgl2.drawing_buffer_height()).ok().filter(|&h| h > 0)?;
    Some(Size::new(width, height))
}

/// Frames drawn into a canvas, which the browser presents.
pub struct CanvasTarget {
    canvas: WebCanvas,
    webgl2: WebGl2RenderingContext,
    /// Maximum drawing buffer dimensions (`min(MAX_TEXTURE_SIZE, MAX_VIEWPORT_DIMS)`).
    max_size: (u32, u32),
    /// The requested size of the next frame.
    size: Size,
    /// The clamped size last written to the canvas.
    canvas_size: Size,
    /// Whether the context preserves its drawing buffer across frames.
    keeps_depth: bool,
    /// The frame's default framebuffer, imported into the backend's `GlGpu`.
    image: FrameImports,
}

impl CanvasTarget {
    /// A backend on the WebGL2 context of `canvas`, which the canvas makes
    /// unless it has one, and a target that draws into the canvas, whose
    /// drawing buffer becomes `size` pixels. Backends on one canvas share
    /// its context, and each draws whole frames into it. The
    /// drawing buffer has a depth and a stencil buffer and no antialiasing,
    /// and its colors are premultiplied by their alpha, as the map draws
    /// them. A context that the canvas makes asks the browser for the GPU
    /// that `power_preference` prefers.
    ///
    /// The context stays with the canvas after the backend and the target
    /// drop, so that a later backend can draw into the same canvas. Browsers
    /// keep only about 16 WebGL contexts at once and lose the oldest past
    /// that; a host done with a canvas frees its context with
    /// `WEBGL_lose_context`'s `loseContext()`.
    ///
    /// Fails with [`ErrorKind::Unsupported`](mln_gfx::ErrorKind) when the
    /// browser makes no WebGL2 context, and with
    /// [`ErrorKind::Failed`](mln_gfx::ErrorKind) when it throws or hands
    /// back a lost context.
    pub fn with_backend(
        canvas: impl Into<WebCanvas>,
        size: Size,
        power_preference: PowerPreference,
    ) -> Result<(RendererBackend, CanvasTarget), Error> {
        let canvas = canvas.into();
        let webgl2 = open_webgl2_context(&canvas, power_preference)?;
        let max_size = max_drawing_buffer_dims(&webgl2);
        let canvas_size = clamp_size_to_limits(size, max_size.0, max_size.1);
        canvas.set_size(canvas_size);
        let keeps_depth = preserves_drawing_buffer(&webgl2);
        let platform = CanvasContext::new(webgl2.clone());
        let backend = RendererBackend::from_parts(webgl2.clone(), Box::new(platform));
        Ok((
            backend,
            CanvasTarget { canvas, webgl2, max_size, size, canvas_size, keeps_depth, image: FrameImports::default() },
        ))
    }

    /// A backend on the host's wrapped WebGL2 context `device`, and a target
    /// that draws into `canvas`, which must be the context's own canvas.
    ///
    /// Fails with [`ErrorKind::InvalidArgument`](mln_gfx::ErrorKind) when
    /// `canvas` isn't the wrapped context's canvas, and with
    /// [`ErrorKind::Failed`](mln_gfx::ErrorKind) when the context is lost.
    pub fn with_wrapped(
        device: &crate::web_borrowed::WebGlDevice,
        canvas: impl Into<WebCanvas>,
        size: Size,
    ) -> Result<(RendererBackend, CanvasTarget), Error> {
        let canvas = canvas.into();
        if !device.matches_canvas(canvas.as_js_value()) {
            return Err(Error::invalid_argument(
                "a web canvas target on a wrapped WebGL2 device must use that context's canvas",
            ));
        }
        let webgl2 = device.context().clone();
        let backend = RendererBackend::from_web_gl(device)?;
        let max_size = max_drawing_buffer_dims(&webgl2);
        let canvas_size = clamp_size_to_limits(size, max_size.0, max_size.1);
        canvas.set_size(canvas_size);
        let keeps_depth = preserves_drawing_buffer(&webgl2);
        Ok((
            backend,
            CanvasTarget { canvas, webgl2, max_size, size, canvas_size, keeps_depth, image: FrameImports::default() },
        ))
    }
}

impl FrameTarget for CanvasTarget {
    type Gpu = GlGpu;

    /// Draws the next frame at `size` pixels. The canvas's drawing buffer
    /// takes the size when that frame begins: resizing it clears it, and the
    /// browser would show it cleared after any task that resized it without
    /// drawing.
    fn resize(&mut self, _gpu: &mut GlGpu, size: Size) {
        self.size = size;
    }

    fn begin_frame(&mut self, gpu: &mut GlGpu) -> Option<FrameImage> {
        if let Some(image) = self.image.get() {
            return Some(image);
        }
        let clamped = clamp_size_to_limits(self.size, self.max_size.0, self.max_size.1);
        if clamped != std::mem::replace(&mut self.canvas_size, clamped) {
            self.canvas.set_size(clamped);
        }
        let actual_size = drawing_buffer_size(&self.webgl2)?;
        let keeps_depth = self.keeps_depth;
        self.image.get_or_import(|| {
            let (mut image, imported) = default_framebuffer(gpu, actual_size)?;
            image.keeps_depth = keeps_depth;
            Some((image, imported))
        })
    }

    /// The browser presents the canvas after the task that drew into it.
    fn end_frame(&mut self, gpu: &mut GlGpu) -> Result<Handoff, Error> {
        let flushed = gpu.flush(Wait::No);
        self.image.release(gpu);
        flushed.map_err(|error| Error::failed(format!("Submitting a canvas frame failed: {error}")))?;
        Ok(Handoff::Presented)
    }

    fn tear_down(&mut self, gpu: &mut GlGpu) {
        self.image.release(gpu);
    }
}
