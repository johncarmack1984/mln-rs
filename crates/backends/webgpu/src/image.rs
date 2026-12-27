//! A browser `GPUTexture` imported as a dynamic style image source.

use mln_gfx::gpu::{GpuImageSource, TextureFormat};
use mln_gfx::{Error, Size};
use wasm_bindgen::JsValue;

use crate::gpu::texture_format_code;
use crate::{Device, js};

/// A single-sample RGBA8 2D `GPUTexture` with `COPY_SRC` usage on the map's
/// device. Submit producer writes on the device's queue before publishing, and
/// leave the texture intact until no frame holds it.
pub struct WebGpuImage {
    device: Device,
    slot: u32,
    size: Size,
    owned: bool,
}

impl GpuImageSource for WebGpuImage {}

impl WebGpuImage {
    /// Retains a host `GPUTexture` made on `device`.
    pub fn new(device: &Device, texture: &JsValue) -> Result<Self, Error> {
        let mut info = [0u32; 2];
        if !js::copy_texture_info(texture, &mut info) {
            return Err(Error::invalid_argument(
                "expected a single-sample 2D rgba8unorm GPUTexture with COPY_SRC usage",
            ));
        }
        let size = Size::new(info[0], info[1]);
        if size.is_empty() {
            return Err(Error::invalid_argument("invalid WebGPU image size"));
        }
        let slot = js::store(texture);
        Ok(Self { device: device.clone(), slot, size, owned: false })
    }

    /// Allocates a renderable RGBA8 texture on `device` for the producer to
    /// fill. Destroyed when dropped.
    pub fn allocate(device: &Device, size: Size) -> Result<Self, Error> {
        if size.is_empty() || size.width.max(size.height) > device.limits().max_texture_dimension_2d {
            return Err(Error::invalid_argument("invalid WebGPU image size"));
        }
        let usage = js::texture_usage::RENDER_ATTACHMENT
            | js::texture_usage::STORAGE_BINDING
            | js::texture_usage::COPY_SRC
            | js::texture_usage::COPY_DST;
        let slot = js::create_texture(
            device.id(),
            size.width,
            size.height,
            1,
            1,
            texture_format_code(TextureFormat::Rgba8Unorm),
            usage,
        );
        Ok(Self { device: device.clone(), slot, size, owned: true })
    }

    /// The underlying browser `GPUTexture`.
    #[must_use]
    pub fn texture(&self) -> JsValue {
        js::get_handle(self.slot)
    }

    /// The texture's dimensions in pixels.
    #[must_use]
    pub fn size(&self) -> Size {
        self.size
    }

    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    pub(crate) fn slot(&self) -> u32 {
        self.slot
    }
}

impl Drop for WebGpuImage {
    fn drop(&mut self) {
        if self.slot != 0 {
            if self.owned {
                js::destroy_free(self.slot);
            } else {
                js::free(self.slot);
            }
        }
    }
}
