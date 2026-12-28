// What a GL backend draws into is a target built on it (`OffscreenTarget`,
// `SurfaceTarget`, `CanvasTarget`, `BorrowedTarget`, `ExportedTarget`).

use std::ops::{Deref, DerefMut};
#[cfg(not(target_family = "wasm"))]
use std::sync::Arc;

use mln_gfx::renderer_backend;

use crate::bytes::Bytes;
use crate::gpu::GlGpu;
use crate::state::State;
use crate::types::Gl;

/// The platform's GL context, which [`GlContext`] makes current around the
/// calls that use it.
pub(crate) trait PlatformContext {
    fn make_current(&mut self);
    fn done_current(&mut self);

    /// Whether something else used the context since the last
    /// `make_current`, so that the GL state cached for it is gone. Reading
    /// it clears it.
    fn take_state_lost(&mut self) -> bool {
        false
    }

    /// Whether a host draws on the context between the backend's uses of
    /// it, with GL state that the backend's binds would change for it.
    fn shared_with_host(&self) -> bool {
        false
    }

    /// The window that the context presents to, for a window's context.
    #[cfg(all(unix, not(target_vendor = "apple")))]
    fn window(&mut self) -> Option<&mut crate::surface_target::EglWindow> {
        None
    }
}

/// A GL context: the platform's, the functions that call it and the GL
/// state last set on it. Each call that uses it makes it current for the
/// call with [`make_current`](Self::make_current); calls inside it keep it
/// current.
pub(crate) struct GlContext {
    // Dropped before the platform's context, which its functions belong to.
    // An `Arc` natively for code that draws beside the backend with a library
    // that wants one (a window's overlay); it stays on the context's thread.
    #[cfg(not(target_family = "wasm"))]
    gl: Arc<Gl>,
    #[cfg(target_family = "wasm")]
    gl: Gl,
    /// The context `gl` calls, for direct browser calls (`ImageBitmap`, host
    /// `WebGLTexture`, `Uint8Array` uploads, and `with_webgl2`).
    #[cfg(target_family = "wasm")]
    webgl2: web_sys::WebGl2RenderingContext,
    /// The browser's losses of `webgl2` before this was made.
    #[cfg(target_family = "wasm")]
    losses: u32,
    state: State,
    platform: Box<dyn PlatformContext>,
    /// How many calls have the context current.
    depth: u32,
}

impl GlContext {
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn new(gl: Gl, platform: Box<dyn PlatformContext>) -> GlContext {
        GlContext { gl: Arc::new(gl), state: State::default(), platform, depth: 0 }
    }

    #[cfg(target_family = "wasm")]
    pub(crate) fn new(webgl2: web_sys::WebGl2RenderingContext, platform: Box<dyn PlatformContext>) -> GlContext {
        let gl = Gl::new(&webgl2);
        let losses = crate::canvas_target::losses(&webgl2);
        GlContext { gl, webgl2, losses, state: State::default(), platform, depth: 0 }
    }

    /// Whether the browser lost the context since this was made: its GL
    /// objects are gone, even once the browser restores the context.
    #[cfg(target_family = "wasm")]
    pub(crate) fn lost(&self) -> bool {
        self.webgl2.is_context_lost() || crate::canvas_target::losses(&self.webgl2) != self.losses
    }

    /// The GL functions, which call the context while it is current.
    pub(crate) fn gl(&self) -> &Gl {
        &self.gl
    }

    /// The GL functions, to share with code that draws on the context's
    /// thread.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn gl_shared(&self) -> &Arc<Gl> {
        &self.gl
    }

    /// Flushes any queued batched WebGL2 commands before returning the raw
    /// `WebGL2RenderingContext`, preserving strict call ordering.
    #[cfg(target_family = "wasm")]
    pub(crate) fn webgl2(&self) -> &web_sys::WebGl2RenderingContext {
        self.gl.flush_cmds();
        &self.webgl2
    }

    /// Returns the raw `WebGL2RenderingContext` without flushing; callers must
    /// flush queued commands (e.g. via `lend_context`) before exposing it.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn webgl2_raw(&self) -> &web_sys::WebGl2RenderingContext {
        &self.webgl2
    }

    /// The GL functions, and the GL state last set on the context, which
    /// calls through them set.
    pub(crate) fn parts(&mut self) -> (&Gl, &mut State) {
        (&self.gl, &mut self.state)
    }

    /// What hands the context bytes of memory.
    pub(crate) fn bytes(&self) -> Bytes<'_> {
        Bytes::new(&self.gl)
    }

    /// [`parts`](Self::parts), with [`bytes`](Self::bytes).
    pub(crate) fn parts_with_bytes(&mut self) -> (&Gl, &mut State, Bytes<'_>) {
        let bytes = Bytes::new(&self.gl);
        (&self.gl, &mut self.state, bytes)
    }

    /// Whether a host draws on the context between the backend's uses of
    /// it.
    pub(crate) fn shared_with_host(&self) -> bool {
        self.platform.shared_with_host()
    }

    /// The platform's context.
    #[cfg(all(unix, not(target_vendor = "apple")))]
    pub(crate) fn platform(&mut self) -> &mut dyn PlatformContext {
        &mut *self.platform
    }

    /// Makes the context current, unless a call outside this one has it
    /// current already. Where something else used the context since, the
    /// cached GL state is forgotten. Each call is ended by a
    /// [`done_current`](Self::done_current).
    pub(crate) fn make_current(&mut self) {
        self.depth += 1;
        if self.depth == 1 {
            self.platform.make_current();
            if self.platform.take_state_lost() {
                self.state.set_dirty();
            }
        }
    }

    /// Ends a [`make_current`](Self::make_current): the outermost one lets
    /// go of the context.
    pub(crate) fn done_current(&mut self) {
        self.depth -= 1;
        if self.depth == 0 {
            #[cfg(target_family = "wasm")]
            if !std::thread::panicking() {
                self.gl.flush_cmds();
            }
            self.platform.done_current();
        }
    }
}

/// A renderer's [`GlGpu`], which owns its GL context.
pub struct RendererBackend {
    /// The `GlGpu` that owns the renderer's resources.
    gpu: GlGpu,
    /// The device whose share group the backend renders in, when created on
    /// one.
    #[cfg(not(target_family = "wasm"))]
    device: Option<crate::device::Device>,
}

impl RendererBackend {
    /// A backend on a context of `device`'s share group.
    ///
    /// Fails with [`ErrorKind::Failed`](mln_gfx::ErrorKind) when EGL makes
    /// no context, and with [`ErrorKind::Unsupported`](mln_gfx::ErrorKind)
    /// on the host's device.
    #[cfg(not(target_family = "wasm"))]
    pub fn new(device: &crate::device::Device) -> Result<Self, mln_gfx::Error> {
        let (gl, platform) = device.create_context()?;
        Ok(Self::from_parts(gl, platform, Some(device.clone())))
    }

    /// A backend on the functions of `platform`'s context, optionally bound to
    /// `device`'s share group.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn from_parts(
        gl: Gl,
        platform: Box<dyn PlatformContext>,
        device: Option<crate::device::Device>,
    ) -> Self {
        let mut gpu = GlGpu::on(GlContext::new(gl, platform));
        if let Some(device) = device.clone() {
            gpu = gpu.with_device(device);
        }
        RendererBackend { gpu, device }
    }

    /// The device the backend renders on, if it was created from one.
    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub fn device(&self) -> Option<&crate::device::Device> {
        self.device.as_ref()
    }

    /// A backend on a canvas's WebGL2 context.
    #[cfg(target_family = "wasm")]
    pub(crate) fn from_parts(webgl2: web_sys::WebGl2RenderingContext, platform: Box<dyn PlatformContext>) -> Self {
        RendererBackend { gpu: GlGpu::on(GlContext::new(webgl2, platform)) }
    }

    /// A backend on a private `OffscreenCanvas`'s WebGL2 context, for
    /// offscreen rendering and readback, on the GPU that `power_preference`
    /// asks the browser for.
    #[cfg(target_arch = "wasm32")]
    pub fn offscreen_web_gl(power_preference: mln_gfx::PowerPreference) -> Result<Self, mln_gfx::Error> {
        crate::canvas_target::offscreen_webgl2_backend(power_preference)
    }

    /// A backend on the host's wrapped WebGL2 context.
    ///
    /// Fails with [`ErrorKind::Failed`](mln_gfx::ErrorKind) when the context
    /// is lost.
    #[cfg(target_arch = "wasm32")]
    pub fn from_web_gl(device: &crate::web_borrowed::WebGlDevice) -> Result<Self, mln_gfx::Error> {
        let webgl2 = device.context().clone();
        crate::canvas_target::check_not_lost(&webgl2)?;
        // The host restores its context, or doesn't.
        crate::canvas_target::watch_for_loss(&webgl2, false);
        Ok(Self::from_parts(webgl2.clone(), Box::new(crate::web_borrowed::HostWebGlContext::new(webgl2))))
    }

    /// Whether the browser lost the backend's WebGL2 context since the
    /// backend was made. Its GL objects are gone, even once the browser
    /// restores the context, and nothing it draws shows.
    #[cfg(target_family = "wasm")]
    #[must_use]
    pub fn context_lost(&self) -> bool {
        self.gpu.context().lost()
    }

    /// Runs `f` with the backend's `WebGL2RenderingContext` and marks the
    /// backend's cached GL state dirty so the next render rebinds what it
    /// needs.
    #[cfg(target_arch = "wasm32")]
    pub fn with_webgl2<R>(&self, f: impl FnOnce(&web_sys::WebGl2RenderingContext) -> R) -> R {
        let gl = self.gpu.context().webgl2();
        let result = f(gl);
        let _ = js_sys::Reflect::set(
            gl,
            &wasm_bindgen::JsValue::from_str("mlnLastUser"),
            &wasm_bindgen::JsValue::from(0u32),
        );
        result
    }

    /// `GL_RENDERER`: the name of the GL implementation.
    #[must_use]
    pub fn renderer_name(&self) -> String {
        self.gpu.renderer_name().to_owned()
    }

    /// The backend's context.
    #[cfg(test)]
    pub(crate) fn context(&self) -> &GlContext {
        self.gpu.context()
    }
}

/// A GL context sharing textures with a [`Device`](crate::Device), for hosts
/// that draw dynamic [`GlImage`](crate::GlImage)s on the map's share group.
#[cfg(not(target_arch = "wasm32"))]
pub struct SharedContext {
    device: crate::device::Device,
    gl: Gl,
    platform: Box<dyn PlatformContext>,
}

// SAFETY: `SharedContext` is only made current inside `with_gl(&mut self, ...)`,
// which releases the context before returning; moving an uncurrent GL context
// between threads is safe when only one thread accesses it at a time.
#[cfg(not(target_arch = "wasm32"))]
unsafe impl Send for SharedContext {}

#[cfg(not(target_arch = "wasm32"))]
impl SharedContext {
    /// Creates a context in `device`'s share group (or a turn in its single
    /// context).
    pub fn new(device: &crate::device::Device) -> Result<Self, mln_gfx::Error> {
        let (gl, platform) = device.create_context()?;
        Ok(Self { device: device.clone(), gl, platform })
    }

    /// Runs `f` with this context current on the calling thread, then releases
    /// it and restores any previous context.
    pub fn with_gl<R>(&mut self, f: impl FnOnce(&glow::Context) -> R) -> R {
        self.platform.make_current();
        self.device.drain_retired_textures(&self.gl);
        let result = f(&self.gl);
        self.platform.done_current();
        result
    }
}

/// The backend's [`GlGpu`], lent with its context current: the calls in
/// between don't each make it current and release it, which flushes on
/// Mesa. The scope's end leaves no samplers bound on a context that a host
/// draws on too, and in debug builds logs an error GL recorded; a scope
/// that a panic unwinds through only releases the context.
pub struct GlScope<'a> {
    gpu: &'a mut GlGpu,
}

impl Deref for GlScope<'_> {
    type Target = GlGpu;

    fn deref(&self) -> &GlGpu {
        self.gpu
    }
}

impl DerefMut for GlScope<'_> {
    fn deref_mut(&mut self) -> &mut GlGpu {
        self.gpu
    }
}

impl Drop for GlScope<'_> {
    fn drop(&mut self) {
        // No GL calls while a panic unwinds, which a panic in them would
        // turn into an abort.
        if !std::thread::panicking() {
            self.gpu.end_frame();
        }
        self.gpu.context_mut().done_current();
    }
}

impl renderer_backend::RendererBackend for RendererBackend {
    type Gpu = GlGpu;
    type Scope<'a> = GlScope<'a>;

    /// Lends the `GlGpu` with the context current until the scope drops.
    fn gpu(&mut self) -> GlScope<'_> {
        self.gpu.context_mut().make_current();
        GlScope { gpu: &mut self.gpu }
    }
}
