//! WebGPU backend glue for targets, rings, surfaces, and devices.

use mln_gfx::{SyncKind, SyncPlan};
use mln_style::error::Error;

#[cfg(has_native_webgpu)]
use super::adapter_index;
#[cfg(has_native_webgpu)]
use crate::target::device::{Adapter, BackendType};
use crate::target::device::{
    BorrowedRing, DepthStencilFormat, Device, FrameDepth, FrameTexture, FrameTextureKind, NativeTexture,
    PowerPreference, RingKind, Surface, SurfaceKind, SurfaceOverlay,
};
#[cfg(has_wasm_webgpu)]
use crate::target::device::{CanvasFormat, DeviceOptions};
use crate::target::local::{BackendRef, Borrowed, FramesInit, Gfx, LocalBackend, Target, gfx, overlay_of};
use crate::target::{gfx_error, webgpu_backend};

impl BorrowedRing {
    /// A ring of the host's WebGPU textures, of the WebGPU device that
    /// renders into them.
    #[must_use]
    pub fn webgpu(textures: webgpu_backend::BorrowedTextures) -> BorrowedRing {
        BorrowedRing { kind: RingKind::WebGpu(textures) }
    }
}

#[cfg(has_native_webgpu)]
impl Surface {
    /// A surface that the host made with the instance of the WebGPU
    /// [`Device`] that the session renders on.
    pub fn wgpu(surface: wgpu::Surface<'static>) -> Surface {
        Surface::of(SurfaceKind::Wgpu(surface))
    }
}

impl Device {
    /// The host's WebGPU device and queue, which `instance` made. The
    /// session configures its surfaces with `format`, which each surface
    /// must support.
    #[cfg(has_native_webgpu)]
    #[must_use]
    pub fn webgpu(
        instance: wgpu::Instance,
        device: wgpu::Device,
        queue: wgpu::Queue,
        format: wgpu::TextureFormat,
    ) -> Device {
        Device::WebGpu(webgpu_backend::Device::from_wgpu(Some(instance), device, queue, Some(format)))
    }

    /// In the browser, wraps the host's `GPUDevice` so sessions and dynamic
    /// textures share its queue.
    #[cfg(has_wasm_webgpu)]
    pub fn web_gpu(device: &wasm_bindgen::JsValue) -> Result<Device, Error> {
        webgpu_backend::Device::from_raw(device).map(Device::WebGpu).map_err(gfx_error)
    }

    /// Starts requesting the browser's WebGPU device without using Rust futures.
    #[cfg(has_wasm_webgpu)]
    #[doc(hidden)]
    pub fn request_web_gpu_promise() -> js_sys::Promise {
        webgpu_backend::Device::request_promise(webgpu_backend::DeviceOptions::default())
    }

    /// Completes a browser WebGPU device request from [`request_web_gpu_promise`].
    #[cfg(has_wasm_webgpu)]
    #[doc(hidden)]
    pub fn web_gpu_from_request_result(
        result: Result<wasm_bindgen::JsValue, wasm_bindgen::JsValue>,
    ) -> Result<Device, Error> {
        webgpu_backend::Device::from_request_result(result).map(Device::WebGpu).map_err(gfx_error)
    }

    /// In the browser, the library's device on the browser's WebGPU and the
    /// adapter it picks, which arrive asynchronously. A surface session on a
    /// canvas without a device asks for one itself, and attaches once it
    /// has it.
    ///
    /// Fails as [`webgpu_backend::Device::request`] does.
    #[cfg(has_wasm_webgpu)]
    pub async fn request_web_gpu() -> Result<Device, Error> {
        Self::request_web_gpu_with_options(DeviceOptions::default()).await
    }

    /// In the browser, the library's device on the browser's WebGPU and the
    /// adapter that `options.power_preference` prefers, which arrive
    /// asynchronously.
    ///
    /// Fails with [`ErrorKind::Unsupported`](mln_style::error::ErrorKind)
    /// for an `options.adapter`, as the browser picks the adapter, and as
    /// [`webgpu_backend::Device::request_with_options`] does.
    #[cfg(has_wasm_webgpu)]
    pub async fn request_web_gpu_with_options(options: DeviceOptions) -> Result<Device, Error> {
        if options.adapter.is_some() {
            return Err(Error::unsupported("the browser picks the WebGPU adapter"));
        }
        let options =
            webgpu_backend::DeviceOptions { power_preference: wgpu_power_preference(options.power_preference) };
        webgpu_backend::Device::request_with_options(options).await.map(Device::WebGpu).map_err(gfx_error)
    }
}

pub(in super::super) fn ring_depth_stencil_format(
    textures: &webgpu_backend::BorrowedTextures,
) -> Option<DepthStencilFormat> {
    let texture = textures.depth_textures.first()?;
    webgpu_backend::depth_stencil_format(texture.format())
}

pub(in super::super) fn ring_same_texture(
    textures: &webgpu_backend::BorrowedTextures,
    slot: usize,
    others: &webgpu_backend::BorrowedTextures,
    other_slot: usize,
) -> bool {
    textures.textures.get(slot).is_some_and(|texture| others.textures.get(other_slot) == Some(texture))
}

pub(in super::super) fn ring_texture(textures: &webgpu_backend::BorrowedTextures, slot: usize) -> Option<FrameTexture> {
    textures.textures.get(slot).map(|_| FrameTexture {
        size: textures.size,
        kind: FrameTextureKind::WebGpu,
        native: None,
        depth: (!textures.depth_textures.is_empty())
            .then_some(FrameDepth { texture: NativeTexture::WebGpu, export: None }),
    })
}

#[cfg(has_native_webgpu)]
pub(in super::super) fn create_device(
    adapter: Option<Adapter>,
    power_preference: PowerPreference,
) -> Result<Device, Error> {
    let options = webgpu_backend::DeviceOptions {
        adapter_index: adapter_index(BackendType::WebGPU, adapter)?,
        power_preference: wgpu_power_preference(power_preference),
    };
    webgpu_backend::Device::with_options(options).map(Device::WebGpu).map_err(gfx_error)
}

#[cfg(has_wasm_webgpu)]
use mln_webgpu::PowerPreference as BackendPreference;
#[cfg(has_native_webgpu)]
use wgpu::PowerPreference as BackendPreference;

fn wgpu_power_preference(preference: PowerPreference) -> BackendPreference {
    match preference {
        PowerPreference::Default => BackendPreference::None,
        PowerPreference::LowPower => BackendPreference::LowPower,
        PowerPreference::HighPerformance => BackendPreference::HighPerformance,
    }
}

pub(in super::super) fn borrowed_sync_kinds(textures: &webgpu_backend::BorrowedTextures) -> Result<SyncPlan, Error> {
    textures.check().map_err(gfx_error)?;
    Ok(webgpu_backend::BorrowedTextures::sync_kinds())
}

/// A wgpu surface of `kind`, made with the instance of `backend`'s device
/// where the host didn't make it.
#[cfg(has_native_webgpu)]
fn surface(backend: &webgpu_backend::RendererBackend, kind: SurfaceKind) -> Result<wgpu::Surface<'static>, Error> {
    let instance = || {
        backend
            .device()
            .instance()
            .ok_or_else(|| Error::invalid_argument("the session's device has no instance to make a surface with"))
    };
    let made = match kind {
        #[cfg(has_native_webgpu)]
        SurfaceKind::Wgpu(surface) => return Ok(surface),
        SurfaceKind::Window(window) => instance()?.create_surface(mln_gfx::window::with_win32_hinstance(window)),
        #[cfg(has_metal)]
        SurfaceKind::MetalLayer(_) => return Err(Error::unsupported("a Metal layer presents on a Metal device")),
        #[cfg(has_vulkan)]
        SurfaceKind::Vulkan(_) => return Err(Error::unsupported("a Vulkan surface presents on a Vulkan device")),
        #[cfg(has_native_gl)]
        SurfaceKind::Gl(_) => return Err(Error::unsupported("an EGL surface presents on an OpenGL device")),
        #[cfg(has_d3d12)]
        SurfaceKind::D3d12Composition { .. } => {
            return Err(Error::unsupported("a composition swap chain presents on a D3D12 device"));
        }
    };
    made.map_err(|error| Error::failed(format!("can't make a surface on the window: {error}")))
}

impl LocalBackend for webgpu_backend::RendererBackend {
    type RingTextures = webgpu_backend::BorrowedTextures;

    fn ring_textures(ring: RingKind) -> Option<Self::RingTextures> {
        match ring {
            RingKind::WebGpu(textures) => Some(textures),
            _ => None,
        }
    }

    fn by_type(&self) -> BackendRef<'_> {
        BackendRef::WebGpu(self)
    }

    fn borrowed(&mut self, textures: Self::RingTextures, producer: SyncKind) -> Result<Box<dyn Borrowed<Self>>, Error> {
        Ok(Box::new(webgpu_backend::BorrowedTarget::new(self, textures, producer).map_err(gfx_error)?))
    }

    fn surface(
        &mut self,
        target_surface: Surface,
        overlay: Option<SurfaceOverlay>,
        size: mln_gfx::Size,
    ) -> Result<Target<Self>, Error> {
        let kind = target_surface.kind;
        let overlay = overlay_of(overlay, |overlay| {
            if let SurfaceOverlay::WebGpu(overlay) = overlay { Ok(overlay) } else { Err(overlay) }
        })?;
        #[cfg(has_native_webgpu)]
        let mut target = {
            let options = webgpu_backend::SurfaceOptions {
                cap_frame_rate: target_surface.cap_frame_rate,
                ..webgpu_backend::SurfaceOptions::default()
            };
            webgpu_backend::SurfaceTarget::new(self, surface(self, kind)?, size, options).map_err(gfx_error)?
        };
        #[cfg(has_wasm_webgpu)]
        let mut target = {
            let SurfaceKind::WebCanvas { canvas, format } = kind else {
                return Err(Error::unsupported("browser WebGPU requires a canvas"));
            };
            let format = format.map(|format| match format {
                CanvasFormat::Bgra8Unorm => mln_webgpu::SurfaceFormat::Bgra8Unorm,
                CanvasFormat::Rgba8Unorm => mln_webgpu::SurfaceFormat::Rgba8Unorm,
                CanvasFormat::Rgba16Float => mln_webgpu::SurfaceFormat::Rgba16Float,
            });
            let options = mln_webgpu::SurfaceOptions { format, cap_frame_rate: target_surface.cap_frame_rate };
            mln_webgpu::SurfaceTarget::from_canvas(self, &canvas, size, options).map_err(gfx_error)?
        };
        target.set_overlay(overlay);
        Ok(Box::new(target))
    }
}

pub(in super::super) fn new_gfx(device: &webgpu_backend::Device, init: FramesInit<'_>) -> Result<Box<dyn Gfx>, Error> {
    gfx(webgpu_backend::RendererBackend::new(device), init)
}
