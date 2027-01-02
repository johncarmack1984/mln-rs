//! The browser owns the WebGPU objects. Draw commands use integer slots so
//! an entire pass crosses the Wasm boundary as one borrowed slice.

use wasm_bindgen::prelude::*;

/// `GPUBufferUsage` bitflags (WebGPU spec).
pub(crate) mod buffer_usage {
    pub(crate) const MAP_READ: u32 = 0x0001;
    pub(crate) const COPY_DST: u32 = 0x0008;
    pub(crate) const INDEX: u32 = 0x0010;
    pub(crate) const VERTEX: u32 = 0x0020;
    pub(crate) const UNIFORM: u32 = 0x0040;
    pub(crate) const STORAGE: u32 = 0x0080;
}

/// `GPUTextureUsage` bitflags (WebGPU spec).
pub(crate) mod texture_usage {
    pub(crate) const COPY_SRC: u32 = 0x01;
    pub(crate) const COPY_DST: u32 = 0x02;
    pub(crate) const TEXTURE_BINDING: u32 = 0x04;
    pub(crate) const STORAGE_BINDING: u32 = 0x08;
    pub(crate) const RENDER_ATTACHMENT: u32 = 0x10;
    pub(crate) const TRANSIENT_ATTACHMENT: u32 = 0x20;
}

/// `GPUShaderStage` bitflags (WebGPU spec).
pub(crate) mod shader_stage {
    pub(crate) const VERTEX: u32 = 0x1;
    pub(crate) const FRAGMENT: u32 = 0x2;
}

/// Bind group layout entry kinds encoded for [`create_bind_group_layout`].
pub(crate) mod bgl_kind {
    pub(crate) const UNIFORM: u32 = 0;
    pub(crate) const READ_ONLY_STORAGE: u32 = 1;
    pub(crate) const UNIFORM_DYNAMIC_INDEX: u32 = 2;
    pub(crate) const SAMPLER_FILTERING: u32 = 3;
    pub(crate) const SAMPLER_NON_FILTERING: u32 = 4;
    pub(crate) const TEXTURE_FLOAT: u32 = 5;
    pub(crate) const TEXTURE_UNFILTERABLE_FLOAT: u32 = 6;
    pub(crate) const COMPARISON: u32 = 7;
    pub(crate) const DEPTH: u32 = 8;
}

/// Command stream opcodes encoded for [`exec_cmds`] and [`record_bundle`].
pub(crate) mod cmd {
    pub(crate) const SET_PIPELINE: u32 = 0;
    pub(crate) const SET_BIND_GROUP: u32 = 1;
    pub(crate) const SET_BIND_GROUP_DYNAMIC: u32 = 2;
    pub(crate) const SET_VERTEX_BUFFER: u32 = 3;
    pub(crate) const SET_INDEX_BUFFER: u32 = 4;
    pub(crate) const DRAW_INDEXED: u32 = 5;
    pub(crate) const SET_VIEWPORT: u32 = 6;
    pub(crate) const SET_SCISSOR: u32 = 7;
    pub(crate) const SET_STENCIL_REF: u32 = 8;
    pub(crate) const SET_BLEND_CONSTANT: u32 = 9;
    pub(crate) const EXECUTE_BUNDLE: u32 = 10;
    pub(crate) const SET_DRAW_INDEX: u32 = 11;
}

/// Format code sentinel meaning no attachment.
pub(crate) const NO_FORMAT: u8 = 255;

/// Copy buffer alignment (bytes) required by WebGPU.
pub(crate) const COPY_BUFFER_ALIGNMENT: u64 = 4;

/// Copy bytes-per-row alignment (bytes) required by WebGPU.
pub(crate) const COPY_BYTES_PER_ROW_ALIGNMENT: usize = 256;

/// Handle with RAII release of its JS table slot on drop.
#[derive(Debug)]
pub(crate) struct Handle(u32);

impl Handle {
    pub(crate) fn new(id: u32) -> Self {
        Self(id)
    }

    pub(crate) fn id(&self) -> u32 {
        self.0
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        if self.0 != 0 {
            free(self.0);
        }
    }
}

#[wasm_bindgen(module = "/src/webgpu.js")]
extern "C" {
    pub(crate) fn store(texture: &JsValue) -> u32;
    pub(crate) fn texture_info(texture: &JsValue, info: &mut [u32]) -> bool;
    pub(crate) fn copy_texture_info(texture: &JsValue, info: &mut [u32]) -> bool;
    pub(crate) fn same_object(a: u32, b: u32) -> bool;
    pub(crate) fn copy_texture_regions(enc: u32, src: u32, dst: u32, regions: &[u32]);
    pub(crate) fn retire(slots: &[u32]);
    pub(crate) fn mip_pipeline(device: u32, code: &str, format: u8, compute: bool) -> u32;
    pub(crate) fn mip_chain(device: u32, program: u32, texture: u32, count: u32, compute: bool) -> u32;
    pub(crate) fn generate_mips(encoder: u32, chain: u32, width: u32, height: u32, compute: bool);
    pub(crate) fn create_shader_module(dev: u32, code: &str) -> u32;
    #[wasm_bindgen(catch)]
    pub(crate) fn finish_readback(
        buf: u32,
        rb: u32,
        padded_bpr: u32,
        bpr: u32,
        rows: u32,
        dst: &mut [u8],
    ) -> Result<(), JsValue>;
    pub(crate) fn get_handle(id: u32) -> JsValue;
    pub(crate) fn request_device(pref: u8) -> js_sys::Promise;
    pub(crate) fn settle_promise(promise: &js_sys::Promise, cb: &JsValue);
    pub(crate) fn wrap_device(device: &JsValue) -> JsValue;
    pub(crate) fn free(id: u32);
    pub(crate) fn release_device(dev: u32, state: u32);
    pub(crate) fn destroy_free(id: u32);
    pub(crate) fn preferred_canvas_format() -> u8;
    #[wasm_bindgen(catch)]
    pub(crate) fn configure_context(ctx: u32, dev: u32, fmt: u8, usage: u32, w: u32, h: u32) -> Result<(), JsValue>;
    pub(crate) fn unconfigure_context(ctx: u32);
    pub(crate) fn create_texture(dev: u32, w: u32, h: u32, mips: u32, samples: u8, fmt: u8, usage: u32) -> u32;
    pub(crate) fn create_texture_view(tex: u32, base_mip: u32, mip_count: u32) -> u32;
    pub(crate) fn create_sampler(dev: u32, flags: u32, anisotropy: u16, compare: u8) -> u32;
    pub(crate) fn create_command_encoder(dev: u32) -> u32;
    pub(crate) fn end_pass(pass: u32);
    pub(crate) fn submit(queue: u32, commands: u32);
    pub(crate) fn start_readback(buf: u32) -> u32;
    pub(crate) fn poll_readback(rb: u32) -> u8;
    pub(crate) fn create_buffer(dev: u32, size: f64, usage: u32) -> u32;
    pub(crate) fn create_bind_group_layout(dev: u32, data: &[u32]) -> u32;
    pub(crate) fn create_pipeline_layout(dev: u32, layouts: &[u32], immediate_size: u32) -> u32;
    pub(crate) fn create_bind_group(dev: u32, layout: u32, data: &[u32]) -> u32;
    pub(crate) fn write_buffers(queue: u32, data: &[u8], writes: &[u32]);
    pub(crate) fn exec_cmds(pass: u32, cmds: &[u32]);
    pub(crate) fn record_bundle(dev: u32, color_fmt: u8, depth_fmt: u8, sample_count: u8, cmds: &[u32]) -> u32;
    pub(crate) fn copy_texture_to_buffer(enc: u32, tex: u32, x: u32, y: u32, w: u32, h: u32, buf: u32, bpr: u32);
    pub(crate) fn begin_render_pass(
        enc: u32,
        c_view: u32,
        c_load: u8,
        c_store: u8,
        resolve_view: u32,
        d_view: u32,
        d_ops: u32,
        clears: &[f32],
    ) -> u32;
    pub(crate) fn create_render_pipeline(dev: u32, layout: u32, vs: u32, fs: u32, cfg: &[u32]) -> u32;
    pub(crate) fn current_texture(ctx: u32, out: &mut [u32]) -> u32;
    #[wasm_bindgen(catch)]
    pub(crate) fn get_canvas_context(canvas: &JsValue) -> Result<u32, JsValue>;
    pub(crate) fn write_buffer(queue: u32, buf: u32, offset: f64, data: &[u8]);
    pub(crate) fn write_texture(queue: u32, tex: u32, x: u32, y: u32, w: u32, h: u32, bpr: u32, data: &[u8]);
    #[wasm_bindgen(catch)]
    pub(crate) fn write_buffer_host(
        queue: u32,
        buf: u32,
        offset: f64,
        data: &js_sys::Uint8Array,
        len: u32,
    ) -> Result<(), JsValue>;
    #[wasm_bindgen(catch)]
    pub(crate) fn copy_external_image(
        queue: u32,
        tex: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        bitmap: &web_sys::ImageBitmap,
    ) -> Result<(), JsValue>;
    pub(crate) fn device_lost(st: u32) -> Option<String>;
    pub(crate) fn take_device_error(st: u32) -> Option<String>;
}
