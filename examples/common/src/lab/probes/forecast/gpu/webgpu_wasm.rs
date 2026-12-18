#![expect(unsafe_code, reason = "browser Wasm is single-threaded")]

use mln_engine::image::{GpuImage, WeakGpuImage};
use mln_gfx::Size;
use mln_webgpu::{Device, WebGpuImage};
use wasm_bindgen::prelude::*;

use super::{SHEET_HEIGHT, SHEET_WIDTH};

const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/forecast_sheet.wgsl"));

#[wasm_bindgen(module = "/src/lab/probes/forecast/gpu/webgpu_sheet.js")]
extern "C" {
    #[wasm_bindgen(catch)]
    fn create_sheet_painter(device: &JsValue, wgsl: &str) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(catch)]
    fn render_sheet(painter: &JsValue, texture: &JsValue, seconds: f32) -> Result<(), JsValue>;
    fn destroy_sheet_painter(painter: &JsValue);
}

struct Slot {
    image: WebGpuImage,
    frame: WeakGpuImage,
}

pub(super) struct Painter {
    device: Device,
    raw_device: JsValue,
    js_painter: JsValue,
    slots: Vec<Slot>,
}

// SAFETY: `wasm32-unknown-unknown` runs on one browser thread.
unsafe impl Send for Painter {}

impl Painter {
    pub(super) fn new(device: &Device) -> Option<Self> {
        let raw_device = device.device();
        let js_painter = create_sheet_painter(&raw_device, SHADER)
            .map_err(|error| tracing::warn!(target: "mln_example::lab", ?error, "Cannot build WebGPU forecast painter"))
            .ok()?;
        Some(Self { device: device.clone(), raw_device, js_painter, slots: Vec::new() })
    }

    pub(super) fn matches(&self, device: &Device) -> bool {
        self.raw_device == device.device()
    }

    pub(super) fn render(&mut self, seconds: f32) -> Option<GpuImage> {
        let idx = if let Some(i) = self.slots.iter().position(|slot| !slot.frame.is_live()) {
            i
        } else {
            let image = WebGpuImage::allocate(&self.device, Size::new(SHEET_WIDTH, SHEET_HEIGHT)).ok()?;
            self.slots.push(Slot { image, frame: WeakGpuImage::default() });
            self.slots.len() - 1
        };
        let slot = &mut self.slots[idx];
        let tex = slot.image.texture();
        render_sheet(&self.js_painter, &tex, seconds)
            .map_err(|error| tracing::warn!(target: "mln_example::lab", ?error, "Cannot draw WebGPU forecast sheet"))
            .ok()?;
        let handle = GpuImage::new(WebGpuImage::new(&self.device, &tex).ok()?);
        slot.frame = handle.downgrade();
        Some(handle)
    }
}

impl Drop for Painter {
    fn drop(&mut self) {
        destroy_sheet_painter(&self.js_painter);
    }
}
