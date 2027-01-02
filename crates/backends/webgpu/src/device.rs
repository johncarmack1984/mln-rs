//! Browser WebGPU device, limits, canvas format, and renderer backend.

use std::cell::Cell;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll, Waker};

use mln_gfx::gpu::TextureFormat;
use mln_gfx::{Error, renderer_backend};
use wasm_bindgen::JsCast as _;
use wasm_bindgen::closure::Closure;

use super::gpu::WebGpu;
use super::js;

/// Which adapter the browser prefers when several GPUs are available.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PowerPreference {
    /// Leave the choice to the browser.
    #[default]
    None,
    /// Prefer an integrated / low-power GPU.
    LowPower,
    /// Prefer a discrete / high-performance GPU.
    HighPerformance,
}

/// How to request the browser's WebGPU device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DeviceOptions {
    pub power_preference: PowerPreference,
}

/// A `GPUTextureFormat` that a WebGPU canvas context takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SurfaceFormat {
    Bgra8Unorm,
    Rgba8Unorm,
    Rgba16Float,
}

impl SurfaceFormat {
    pub(crate) fn to_texture_format(self) -> TextureFormat {
        match self {
            Self::Bgra8Unorm => TextureFormat::Bgra8Unorm,
            Self::Rgba8Unorm => TextureFormat::Rgba8Unorm,
            Self::Rgba16Float => TextureFormat::Rgba16Float,
        }
    }

    pub(crate) fn code(self) -> u8 {
        super::gpu::texture_format_code(self.to_texture_format())
    }

    pub(crate) fn from_code(code: u8) -> Self {
        match super::gpu::texture_format_from_code(u32::from(code)) {
            Some(TextureFormat::Bgra8Unorm) => Self::Bgra8Unorm,
            Some(TextureFormat::Rgba16Float) => Self::Rgba16Float,
            _ => Self::Rgba8Unorm,
        }
    }
}

/// Device capabilities and limits reported by the browser WebGPU device.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DeviceLimits {
    pub(crate) min_uniform_buffer_offset_alignment: u32,
    pub(crate) min_storage_buffer_offset_alignment: u32,
    pub(crate) max_texture_dimension_2d: u32,
    pub(crate) max_storage_buffers_per_shader_stage: u32,
    pub(crate) max_storage_textures_per_shader_stage: u32,
    pub(crate) max_compute_workgroup_size_x: u32,
    pub(crate) max_compute_workgroup_size_y: u32,
    pub(crate) max_compute_invocations_per_workgroup: u32,
    pub(crate) has_depth32float_stencil8: bool,
    pub(crate) max_buffer_size: u32,
    pub(crate) is_fallback_adapter: bool,
    pub(crate) immediates: bool,
    pub(crate) transient_attachments: bool,
}

impl DeviceLimits {
    pub(crate) fn supports_compute_mipmaps(&self) -> bool {
        let wg = mln_gfx::webgpu::mipmaps::WORKGROUP;
        self.max_storage_textures_per_shader_stage >= 1
            && self.max_compute_workgroup_size_x >= wg
            && self.max_compute_workgroup_size_y >= wg
            && self.max_compute_invocations_per_workgroup >= wg * wg
    }
}

#[derive(Debug)]
struct DeviceInner {
    device: u32,
    queue: u32,
    state: u32,
    limits: DeviceLimits,
    lost: OnceLock<String>,
}

impl Drop for DeviceInner {
    fn drop(&mut self) {
        js::free(self.queue);
        js::release_device(self.device, self.state);
    }
}

/// A browser WebGPU device that renderers share. Clones share the underlying
/// device handles.
#[derive(Clone, Debug)]
pub struct Device {
    inner: Arc<DeviceInner>,
}

struct PromiseState {
    result: Cell<Option<Result<wasm_bindgen::JsValue, wasm_bindgen::JsValue>>>,
    waker: Cell<Option<Waker>>,
}

/// Minimal `Future` over a `js_sys::Promise` without `wasm-bindgen-futures`.
struct PromiseFuture {
    state: Rc<PromiseState>,
}

impl PromiseFuture {
    fn new(promise: &js_sys::Promise) -> Self {
        let state = Rc::new(PromiseState { result: Cell::new(None), waker: Cell::new(None) });
        let weak = Rc::downgrade(&state);
        let cb = Closure::once_into_js(move |ok: bool, val: wasm_bindgen::JsValue| {
            if let Some(state) = weak.upgrade() {
                state.result.set(Some(if ok { Ok(val) } else { Err(val) }));
                if let Some(waker) = state.waker.take() {
                    waker.wake();
                }
            }
        });
        js::settle_promise(promise, &cb);
        Self { state }
    }
}

impl Future for PromiseFuture {
    type Output = Result<wasm_bindgen::JsValue, wasm_bindgen::JsValue>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if let Some(result) = self.state.result.take() {
            Poll::Ready(result)
        } else {
            self.state.waker.set(Some(cx.waker().clone()));
            Poll::Pending
        }
    }
}

impl Device {
    /// Requests a WebGPU device from the browser using the default adapter
    /// preference.
    pub async fn request() -> Result<Device, Error> {
        Self::request_with_options(DeviceOptions::default()).await
    }

    /// Wraps a host-owned browser `GPUDevice` so render sessions and dynamic
    /// textures share its queue.
    pub fn from_raw(device: &wasm_bindgen::JsValue) -> Result<Device, Error> {
        let result = js::wrap_device(device);
        if result.is_null() {
            return Err(Error::invalid_argument("expected a browser GPUDevice"));
        }
        Self::from_packed(result)
    }

    /// Starts requesting a WebGPU device from the browser using `options`,
    /// returning the JS promise to pass into [`from_request_result`](Self::from_request_result).
    #[doc(hidden)]
    pub fn request_promise(options: DeviceOptions) -> js_sys::Promise {
        let pref = match options.power_preference {
            PowerPreference::None => 0,
            PowerPreference::LowPower => 1,
            PowerPreference::HighPerformance => 2,
        };
        js::request_device(pref)
    }

    /// Completes a device request from the settled [`request_promise`](Self::request_promise).
    #[doc(hidden)]
    pub fn from_request_result(result: Result<wasm_bindgen::JsValue, wasm_bindgen::JsValue>) -> Result<Device, Error> {
        let result = result.map_err(|error| Error::failed(format!("requesting a WebGPU device: {error:?}")))?;
        if result.is_null() {
            return Err(Error::unsupported("the browser has no WebGPU adapter"));
        }
        Self::from_packed(result)
    }

    /// Requests a WebGPU device from the browser using `options`.
    pub async fn request_with_options(options: DeviceOptions) -> Result<Device, Error> {
        Self::from_request_result(PromiseFuture::new(&Self::request_promise(options)).await)
    }

    fn from_packed(result: wasm_bindgen::JsValue) -> Result<Device, Error> {
        let arr: js_sys::Uint32Array = result.dyn_into().map_err(|_| Error::failed("invalid WebGPU device limits"))?;
        let mut info = [0u32; 16];
        if arr.length() != info.len() as u32 {
            return Err(Error::failed("missing WebGPU device limits"));
        }
        arr.copy_to(&mut info);
        let limits = DeviceLimits {
            has_depth32float_stencil8: info[3] != 0,
            min_uniform_buffer_offset_alignment: info[4].max(4),
            min_storage_buffer_offset_alignment: info[5].max(4),
            max_texture_dimension_2d: info[6],
            max_storage_buffers_per_shader_stage: info[7],
            max_storage_textures_per_shader_stage: info[8],
            max_compute_workgroup_size_x: info[9],
            max_compute_workgroup_size_y: info[10],
            max_compute_invocations_per_workgroup: info[11],
            max_buffer_size: info[13],
            is_fallback_adapter: info[12] != 0,
            immediates: info[14] != 0,
            transient_attachments: info[15] != 0,
        };
        let device = Device {
            inner: Arc::new(DeviceInner {
                device: info[0],
                queue: info[1],
                state: info[2],
                limits,
                lost: OnceLock::new(),
            }),
        };
        if limits.max_storage_buffers_per_shader_stage < super::gpu::VERTEX_STAGE_STORAGE_BUFFERS {
            return Err(Error::unsupported("WebGPU device requires at least 5 storage buffers per shader stage"));
        }
        Ok(device)
    }

    /// Why the device was lost, once it is.
    #[must_use]
    pub fn lost(&self) -> Option<&str> {
        if self.inner.lost.get().is_none() {
            let reason = js::device_lost(self.inner.state)?;
            let _ = self.inner.lost.set(reason);
        }
        self.inner.lost.get().map(String::as_str)
    }

    /// Takes the first uncaptured device error since the last drain.
    pub(crate) fn take_error(&self) -> Option<String> {
        let error = js::take_device_error(self.inner.state)?;
        Some(error)
    }

    /// The browser `GPUDevice`, for making textures on the same queue.
    #[must_use]
    pub fn device(&self) -> wasm_bindgen::JsValue {
        js::get_handle(self.id())
    }

    pub(crate) fn id(&self) -> u32 {
        self.inner.device
    }

    pub(crate) fn queue_id(&self) -> u32 {
        self.inner.queue
    }

    pub(crate) fn limits(&self) -> &DeviceLimits {
        &self.inner.limits
    }
}

/// A renderer's backend on a [`Device`]: the [`WebGpu`] that its resources
/// belong to, and that targets built on it import their textures into.
pub struct RendererBackend {
    gpu: WebGpu,
    device: Device,
}

impl RendererBackend {
    /// A backend on `device`.
    #[must_use]
    pub fn new(device: &Device) -> Self {
        RendererBackend { gpu: WebGpu::new(device), device: device.clone() }
    }

    /// The device the backend renders on.
    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }
}

impl renderer_backend::RendererBackend for RendererBackend {
    type Gpu = WebGpu;
    type Scope<'a> = &'a mut WebGpu;

    fn gpu(&mut self) -> &mut WebGpu {
        &mut self.gpu
    }
}
