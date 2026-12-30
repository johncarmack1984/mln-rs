//! Batched WebGL2 context backed by integer handle slots in `src/gl.js`.
//!
//! Hot draw-pass state, bindings, uploads, and draw calls accumulate in a flat
//! [`CmdBuf`] and cross the Wasm->JS boundary in a single `exec_cmds` call on
//! pass end, mid-pass threshold, or before any direct WebGL2 operation.

use std::num::NonZeroU32;

use mln_gfx::util_hash::HashSet;
use parking_lot::Mutex;
use wasm_bindgen::JsCast as _;
use wasm_bindgen::prelude::*;

use crate::web_cmd::CmdBuf;

/// OpenGL / WebGL2 constants and compatibility types used by shared GL modules
/// on `wasm32`, avoiding the `glow` dependency in browser builds.
pub(crate) mod glow {
    pub(crate) struct Version {
        pub(crate) major: u32,
        pub(crate) minor: u32,
        pub(crate) is_embedded: bool,
        pub(crate) vendor_info: String,
    }

    pub(crate) enum PixelUnpackData<'a> {
        Slice(Option<&'a [u8]>),
    }

    macro_rules! gl_consts {
        ($($name:ident = $val:expr;)*) => {
            $(pub(crate) const $name: u32 = $val;)*
        };
    }

    gl_consts! {
        ZERO = 0; ONE = 1; NONE = 0; NO_ERROR = 0;
        POINTS = 0x0000; LINES = 0x0001; LINE_LOOP = 0x0002; LINE_STRIP = 0x0003;
        TRIANGLES = 0x0004; TRIANGLE_STRIP = 0x0005; TRIANGLE_FAN = 0x0006;
        DEPTH_BUFFER_BIT = 0x0100; STENCIL_BUFFER_BIT = 0x0400; COLOR_BUFFER_BIT = 0x4000;
        NEVER = 0x0200; LESS = 0x0201; EQUAL = 0x0202; LEQUAL = 0x0203;
        GREATER = 0x0204; NOTEQUAL = 0x0205; GEQUAL = 0x0206; ALWAYS = 0x0207;
        SRC_COLOR = 0x0300; ONE_MINUS_SRC_COLOR = 0x0301; SRC_ALPHA = 0x0302; ONE_MINUS_SRC_ALPHA = 0x0303;
        DST_ALPHA = 0x0304; ONE_MINUS_DST_ALPHA = 0x0305; DST_COLOR = 0x0306; ONE_MINUS_DST_COLOR = 0x0307;
        SRC_ALPHA_SATURATE = 0x0308;
        FRONT = 0x0404; BACK = 0x0405; FRONT_AND_BACK = 0x0408;
        INVALID_OPERATION = 0x0502; OUT_OF_MEMORY = 0x0505;
        CW = 0x0900; CCW = 0x0901;
        CULL_FACE = 0x0B44; DEPTH_TEST = 0x0B71; STENCIL_TEST = 0x0B90; BLEND = 0x0BE2; SCISSOR_TEST = 0x0C11;
        UNPACK_ALIGNMENT = 0x0CF5; PACK_ALIGNMENT = 0x0D05; MAX_TEXTURE_SIZE = 0x0D33; TEXTURE_2D = 0x0DE1;
        BYTE = 0x1400; UNSIGNED_BYTE = 0x1401; SHORT = 0x1402; UNSIGNED_SHORT = 0x1403;
        INT = 0x1404; UNSIGNED_INT = 0x1405; FLOAT = 0x1406; HALF_FLOAT = 0x140B;
        INVERT = 0x150A; COLOR = 0x1800; DEPTH = 0x1801; STENCIL = 0x1802;
        DEPTH_COMPONENT = 0x1902; RED = 0x1903; RGBA = 0x1908;
        KEEP = 0x1E00; REPLACE = 0x1E01; INCR = 0x1E02; DECR = 0x1E03;
        RENDERER = 0x1F01; VERSION = 0x1F02;
        NEAREST = 0x2600; LINEAR = 0x2601; NEAREST_MIPMAP_LINEAR = 0x2702; LINEAR_MIPMAP_LINEAR = 0x2703;
        TEXTURE_MAG_FILTER = 0x2800; TEXTURE_MIN_FILTER = 0x2801; TEXTURE_WRAP_S = 0x2802; TEXTURE_WRAP_T = 0x2803;
        REPEAT = 0x2901;
        CONSTANT_COLOR = 0x8001; ONE_MINUS_CONSTANT_COLOR = 0x8002;
        CONSTANT_ALPHA = 0x8003; ONE_MINUS_CONSTANT_ALPHA = 0x8004;
        FUNC_ADD = 0x8006; MAX = 0x8008; FUNC_SUBTRACT = 0x800A; FUNC_REVERSE_SUBTRACT = 0x800B;
        RGBA8 = 0x8058; RGB10_A2 = 0x8059; SAMPLES = 0x80A9;
        CLAMP_TO_EDGE = 0x812F; TEXTURE_MAX_LEVEL = 0x813D; DEPTH_COMPONENT16 = 0x81A5;
        DEPTH_STENCIL_ATTACHMENT = 0x821A; CONTEXT_FLAGS = 0x821E; CONTEXT_FLAG_FORWARD_COMPATIBLE_BIT = 0x0001;
        RG = 0x8227; R8 = 0x8229; RG8 = 0x822B; R16F = 0x822D; R32F = 0x822E;
        UNSIGNED_INT_2_10_10_10_REV = 0x8368; ALIASED_LINE_WIDTH_RANGE = 0x846E;
        TEXTURE0 = 0x84C0; DEPTH_STENCIL = 0x84F9; UNSIGNED_INT_24_8 = 0x84FA;
        INCR_WRAP = 0x8507; DECR_WRAP = 0x8508;
        RGBA32F = 0x8814; RGBA16F = 0x881A;
        TEXTURE_COMPARE_MODE = 0x884C; TEXTURE_COMPARE_FUNC = 0x884D; COMPARE_REF_TO_TEXTURE = 0x884E;
        ARRAY_BUFFER = 0x8892; ELEMENT_ARRAY_BUFFER = 0x8893; STATIC_DRAW = 0x88E4; DYNAMIC_DRAW = 0x88E8; DEPTH24_STENCIL8 = 0x88F0;
        UNIFORM_BUFFER = 0x8A11; UNIFORM_BUFFER_OFFSET_ALIGNMENT = 0x8A34;
        ACTIVE_UNIFORM_BLOCKS = 0x8A36; UNIFORM_BLOCK_DATA_SIZE = 0x8A40;
        FRAGMENT_SHADER = 0x8B30; VERTEX_SHADER = 0x8B31;
        SRGB8_ALPHA8 = 0x8C43; READ_FRAMEBUFFER = 0x8CA8; DRAW_FRAMEBUFFER = 0x8CA9;
        DEPTH_COMPONENT32F = 0x8CAC; DEPTH32F_STENCIL8 = 0x8CAD;
        FRAMEBUFFER_COMPLETE = 0x8CD5; COLOR_ATTACHMENT0 = 0x8CE0;
        DEPTH_ATTACHMENT = 0x8D00; STENCIL_ATTACHMENT = 0x8D20;
        FRAMEBUFFER = 0x8D40; RENDERBUFFER = 0x8D41;
        FLOAT_32_UNSIGNED_INT_24_8_REV = 0x8DAD; FRAMEBUFFER_SRGB = 0x8DB9;
    }

    #[cfg(feature = "bench")]
    gl_consts! {
        QUERY_RESULT = 0x8866; QUERY_RESULT_AVAILABLE = 0x8867; TIME_ELAPSED = 0x88BF;
    }
}

macro_rules! slot_id {
    ($($(#[$meta:meta])* $name:ident),* $(,)?) => {
        $(
            $(#[$meta])*
            #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
            pub(crate) struct $name(pub(crate) NonZeroU32);
        )*
    };
}

slot_id!(
    ProgramID,
    ShaderID,
    BufferID,
    TextureID,
    SamplerID,
    VertexArrayID,
    FramebufferID,
    RenderbufferID,
    UniformLocationID,
    #[cfg(feature = "bench")]
    QueryID,
);

#[wasm_bindgen(module = "/src/gl.js")]
extern "C" {
    fn register_context(gl: &web_sys::WebGl2RenderingContext) -> u32;
    fn get_handle(slot: u32) -> JsValue;
    fn free(slot: u32);
    fn init_extensions(ctx: u32) -> String;
    fn exec_cmds(ctx: u32, words: &[u32], data: &[u8]);

    fn create_buffer(ctx: u32) -> u32;
    fn create_vertex_array(ctx: u32) -> u32;
    fn create_texture(ctx: u32) -> u32;
    fn create_sampler(ctx: u32) -> u32;
    fn create_framebuffer(ctx: u32) -> u32;
    fn create_renderbuffer(ctx: u32) -> u32;
    fn create_shader(ctx: u32, kind: u32) -> u32;
    fn create_program(ctx: u32) -> u32;

    fn delete_buffer(ctx: u32, slot: u32);
    fn delete_vertex_array(ctx: u32, slot: u32);
    fn delete_texture(ctx: u32, slot: u32);
    fn delete_sampler(ctx: u32, slot: u32);
    fn delete_framebuffer(ctx: u32, slot: u32);
    fn delete_renderbuffer(ctx: u32, slot: u32);
    fn delete_shader(ctx: u32, slot: u32);
    fn delete_program(ctx: u32, slot: u32);

    fn shader_source(ctx: u32, shader: u32, source: &str);
    fn compile_shader(ctx: u32, shader: u32);
    fn attach_shader(ctx: u32, program: u32, shader: u32);
    fn link_program(ctx: u32, program: u32);
    fn get_program_link_status(ctx: u32, program: u32) -> bool;
    fn get_shader_compile_status(ctx: u32, shader: u32) -> bool;
    fn get_shader_info_log(ctx: u32, shader: u32) -> String;
    fn get_program_info_log(ctx: u32, program: u32) -> String;
    fn get_program_parameter_i32(ctx: u32, program: u32, param: u32) -> i32;
    fn get_active_uniform_block_name(ctx: u32, program: u32, index: u32) -> String;
    fn get_active_uniform_block_parameter_i32(ctx: u32, program: u32, index: u32, param: u32) -> i32;
    fn uniform_block_binding(ctx: u32, program: u32, index: u32, binding: u32);
    fn get_uniform_location(ctx: u32, program: u32, name: &str) -> u32;
    fn get_attrib_location(ctx: u32, program: u32, name: &str) -> i32;

    fn tex_image_2d_null(ctx: u32, t: u32, lvl: i32, ifmt: i32, w: i32, h: i32, b: i32, fmt: u32, ty: u32);
    fn pixel_store_i32(ctx: u32, param: u32, value: i32);
    fn tex_sub_image_2d(ctx: u32, x: i32, y: i32, w: i32, h: i32, format: u32, ty: u32, bytes: &[u8]);
    fn tex_parameter_i32(ctx: u32, target: u32, param: u32, value: i32);
    fn generate_mipmap(ctx: u32, target: u32);
    fn copy_tex_sub_image_2d(ctx: u32, t: u32, lvl: i32, xo: i32, yo: i32, x: i32, y: i32, w: i32, h: i32);
    fn bind_renderbuffer(ctx: u32, target: u32, rb: u32);
    fn renderbuffer_storage(ctx: u32, target: u32, internal_format: u32, width: i32, height: i32);
    fn renderbuffer_storage_multisample(ctx: u32, t: u32, samples: i32, ifmt: u32, w: i32, h: i32);
    fn framebuffer_texture_2d(ctx: u32, target: u32, attachment: u32, textarget: u32, texture: u32, level: i32);
    fn framebuffer_renderbuffer(ctx: u32, target: u32, attachment: u32, rbtarget: u32, rb: u32);
    fn draw_buffers(ctx: u32, bufs: &[u32]);
    fn read_buffer(ctx: u32, src: u32);
    fn check_framebuffer_status(ctx: u32, target: u32) -> u32;
    fn sampler_parameter_i32(ctx: u32, sampler: u32, param: u32, value: i32);
    fn sampler_parameter_f32(ctx: u32, sampler: u32, param: u32, value: f32);

    fn buffer_data(ctx: u32, target: u32, bytes: &[u8], usage: u32);
    fn buffer_sub_data(ctx: u32, target: u32, offset: i32, bytes: &[u8]);
    fn read_pixels(ctx: u32, x: i32, y: i32, w: i32, h: i32, dst: &mut [u8]);

    fn get_error(ctx: u32) -> u32;
    fn finish(ctx: u32);
    fn flush(ctx: u32);
    fn get_parameter_i32(ctx: u32, param: u32) -> i32;
    fn get_parameter_f32(ctx: u32, param: u32) -> f32;
    fn get_parameter_f32_slice(ctx: u32, param: u32, out: &mut [f32]);
    fn get_parameter_string(ctx: u32, param: u32) -> String;

    #[cfg(feature = "bench")]
    fn create_query(ctx: u32) -> u32;
    #[cfg(feature = "bench")]
    fn begin_query(ctx: u32, target: u32, query: u32);
    #[cfg(feature = "bench")]
    fn end_query(ctx: u32, target: u32);
    #[cfg(feature = "bench")]
    fn get_query_parameter_u32(ctx: u32, query: u32, param: u32) -> u32;
    #[cfg(feature = "bench")]
    fn get_query_parameter_u64(ctx: u32, query: u32, param: u32) -> f64;
    #[cfg(feature = "bench")]
    fn delete_query(ctx: u32, slot: u32);
}

fn slot_result<T>(slot: u32, wrap: fn(NonZeroU32) -> T, kind: &str) -> Result<T, String> {
    NonZeroU32::new(slot).map(wrap).ok_or_else(|| format!("WebGL2 could not create {kind}"))
}

pub(crate) struct WebGl {
    ctx_slot: u32,
    cmds: Mutex<CmdBuf>,
    version: glow::Version,
    supported_extensions: HashSet<String>,
}

impl Drop for WebGl {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            self.flush_cmds();
        }
        free(self.ctx_slot);
    }
}

macro_rules! batched {
    ($( $(#[$meta:meta])* $name:ident ( $($arg:ident : $ty:ty),* ) => $cmd:ident ( $($expr:expr),* ); )*) => {
        $(
            $(#[$meta])*
            pub(crate) unsafe fn $name(&self, $($arg: $ty),*) {
                self.cmds.lock().$cmd($($expr),*);
            }
        )*
    };
}

macro_rules! direct {
    ($( $(#[$meta:meta])* $name:ident ( $($arg:ident : $ty:ty),* ) $(-> $ret:ty)? => $js:ident ( $($expr:expr),* ); )*) => {
        $(
            $(#[$meta])*
            pub(crate) unsafe fn $name(&self, $($arg: $ty),*) $(-> $ret)? {
                $js(self.ctx_slot, $($expr),*)
            }
        )*
    };
}

macro_rules! flushed {
    ($( $(#[$meta:meta])* $name:ident ( $($arg:ident : $ty:ty),* ) $(-> $ret:ty)? => $js:ident ( $($expr:expr),* ); )*) => {
        $(
            $(#[$meta])*
            pub(crate) unsafe fn $name(&self, $($arg: $ty),*) $(-> $ret)? {
                self.flush_cmds();
                $js(self.ctx_slot, $($expr),*)
            }
        )*
    };
}

macro_rules! creators {
    ($( $(#[$meta:meta])* $name:ident -> $id:ident ($kind:literal); )*) => {
        $(
            $(#[$meta])*
            pub(crate) unsafe fn $name(&self) -> Result<$id, String> {
                slot_result($name(self.ctx_slot), $id, $kind)
            }
        )*
    };
}

impl WebGl {
    pub(crate) fn new(webgl2: &web_sys::WebGl2RenderingContext) -> Self {
        let ctx_slot = register_context(webgl2);
        let raw_version = get_parameter_string(ctx_slot, glow::VERSION);
        let vendor_info = raw_version
            .strip_prefix("WebGL ")
            .and_then(|rest| rest.split_once(' ').map(|(_, info)| info))
            .unwrap_or(&raw_version)
            .to_owned();
        let version = glow::Version { major: 3, minor: 0, is_embedded: true, vendor_info };
        let supported_extensions = init_extensions(ctx_slot).split_whitespace().map(str::to_owned).collect();
        Self { ctx_slot, cmds: Mutex::new(CmdBuf::default()), version, supported_extensions }
    }

    pub(crate) fn flush_cmds(&self) {
        let mut cmds = self.cmds.lock();
        if cmds.is_empty() {
            return;
        }
        exec_cmds(self.ctx_slot, cmds.cmds(), cmds.data());
        cmds.clear();
    }

    pub(crate) fn web_framebuffer(framebuffer: FramebufferID) -> Option<web_sys::WebGlFramebuffer> {
        get_handle(framebuffer.0.get()).dyn_into::<web_sys::WebGlFramebuffer>().ok()
    }

    pub(crate) fn tex_sub_image_2d_raw(&self, [x, y, w, h]: [i32; 4], format: u32, kind: u32, bytes: &[u8]) {
        self.flush_cmds();
        tex_sub_image_2d(self.ctx_slot, x, y, w, h, format, kind, bytes);
    }

    pub(crate) fn read_pixels_rgba(&self, [x, y, w, h]: [i32; 4], pixels: &mut [u8]) {
        self.flush_cmds();
        read_pixels(self.ctx_slot, x, y, w, h, pixels);
    }

    pub(crate) fn version(&self) -> &glow::Version {
        &self.version
    }

    pub(crate) fn supported_extensions(&self) -> &HashSet<String> {
        &self.supported_extensions
    }

    batched! {
        use_program(p: Option<ProgramID>) => use_program(p.map_or(0, |id| id.0.get()));
        bind_vertex_array(v: Option<VertexArrayID>) => bind_vertex_array(v.map_or(0, |id| id.0.get()));
        bind_buffer(t: u32, b: Option<BufferID>) => bind_buffer(t, b.map_or(0, |id| id.0.get()));
        bind_buffer_range(t: u32, idx: u32, b: Option<BufferID>, off: i32, sz: i32) =>
            bind_buffer_range(t, idx, b.map_or(0, |id| id.0.get()), off, sz);
        active_texture(tex: u32) => active_texture(tex);
        bind_texture(t: u32, tex: Option<TextureID>) => bind_texture(t, tex.map_or(0, |id| id.0.get()));
        bind_sampler(unit: u32, s: Option<SamplerID>) => bind_sampler(unit, s.map_or(0, |id| id.0.get()));
        enable(cap: u32) => enable(cap);
        disable(cap: u32) => disable(cap);
        depth_func(func: u32) => depth_func(func);
        depth_mask(flag: bool) => depth_mask(flag);
        depth_range(near: f64, far: f64) => depth_range(near, far);
        stencil_func(func: u32, r: i32, mask: u32) => stencil_func(func, r, mask);
        stencil_op(fail: u32, zfail: u32, zpass: u32) => stencil_op(fail, zfail, zpass);
        stencil_mask(mask: u32) => stencil_mask(mask);
        blend_color(r: f32, g: f32, b: f32, a: f32) => blend_color(r, g, b, a);
        blend_equation(mode: u32) => blend_equation(mode);
        blend_func(src: u32, dst: u32) => blend_func(src, dst);
        color_mask(r: bool, g: bool, b: bool, a: bool) => color_mask(r, g, b, a);
        cull_face(mode: u32) => cull_face(mode);
        front_face(mode: u32) => front_face(mode);
        line_width(w: f32) => line_width(w);
        viewport(x: i32, y: i32, w: i32, h: i32) => viewport(x, y, w, h);
        scissor(x: i32, y: i32, w: i32, h: i32) => scissor(x, y, w, h);
        bind_framebuffer(t: u32, fb: Option<FramebufferID>) => bind_framebuffer(t, fb.map_or(0, |id| id.0.get()));
        clear_color(r: f32, g: f32, b: f32, a: f32) => clear_color(r, g, b, a);
        clear_depth(d: f64) => clear_depth(d);
        clear_stencil(s: i32) => clear_stencil(s);
        clear(mask: u32) => clear_buffers(mask);
        buffer_data_size(t: u32, sz: i32, usage: u32) => buffer_data_size(t, sz, usage);
        invalidate_framebuffer(t: u32, attachments: &[u32]) => invalidate_framebuffer(t, attachments);
        #[expect(clippy::too_many_arguments, reason = "matches glBlitFramebuffer's 10 parameters")]
        blit_framebuffer(sx0: i32, sy0: i32, sx1: i32, sy1: i32, dx0: i32, dy0: i32, dx1: i32, dy1: i32, mask: u32, filter: u32) =>
            blit_framebuffer(sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, mask, filter);
        enable_vertex_attrib_array(index: u32) => enable_vertex_attrib_array(index);
        vertex_attrib_pointer_f32(idx: u32, sz: i32, ty: u32, norm: bool, stride: i32, off: i32) =>
            vertex_attrib_pointer_f32(idx, sz, ty, norm, stride, off);
        vertex_attrib_divisor(index: u32, divisor: u32) => vertex_attrib_divisor(index, divisor);
    }

    pub(crate) unsafe fn uniform_1_i32(&self, location: Option<&UniformLocationID>, x: i32) {
        if let Some(loc) = location {
            self.cmds.lock().uniform_1_i32(loc.0.get(), x);
        }
    }

    pub(crate) unsafe fn uniform_1_u32(&self, location: Option<&UniformLocationID>, x: u32) {
        if let Some(loc) = location {
            self.cmds.lock().uniform_1_u32(loc.0.get(), x);
        }
    }

    pub(crate) unsafe fn uniform_1_f32(&self, location: Option<&UniformLocationID>, x: f32) {
        if let Some(loc) = location {
            self.cmds.lock().uniform_1_f32(loc.0.get(), x);
        }
    }

    pub(crate) unsafe fn uniform_2_f32(&self, location: Option<&UniformLocationID>, x: f32, y: f32) {
        if let Some(loc) = location {
            self.cmds.lock().uniform_2_f32(loc.0.get(), x, y);
        }
    }

    pub(crate) unsafe fn uniform_3_f32(&self, location: Option<&UniformLocationID>, x: f32, y: f32, z: f32) {
        if let Some(loc) = location {
            self.cmds.lock().uniform_3_f32(loc.0.get(), x, y, z);
        }
    }

    pub(crate) unsafe fn uniform_4_f32(&self, location: Option<&UniformLocationID>, x: f32, y: f32, z: f32, w: f32) {
        if let Some(loc) = location {
            self.cmds.lock().uniform_4_f32(loc.0.get(), x, y, z, w);
        }
    }

    pub(crate) unsafe fn uniform_4_u32(&self, location: Option<&UniformLocationID>, x: u32, y: u32, z: u32, w: u32) {
        if let Some(loc) = location {
            self.cmds.lock().uniform_4_u32(loc.0.get(), x, y, z, w);
        }
    }

    pub(crate) unsafe fn uniform_4_f32_slice(&self, location: Option<&UniformLocationID>, values: &[f32]) {
        if let Some(loc) = location {
            self.cmds.lock().uniform_4_f32_slice(loc.0.get(), values);
        }
    }

    pub(crate) unsafe fn uniform_matrix_4_f32_slice(
        &self,
        location: Option<&UniformLocationID>,
        _transpose: bool,
        values: &[f32],
    ) {
        if let Some(loc) = location {
            self.cmds.lock().uniform_matrix_4_f32_slice(loc.0.get(), values);
        }
    }

    pub(crate) unsafe fn draw_elements(&self, mode: u32, count: i32, element_type: u32, offset: i32) {
        let flush = {
            let mut cmds = self.cmds.lock();
            cmds.draw_elements(mode, count, element_type, offset);
            cmds.cmds().len() >= crate::web_cmd::FLUSH_WORDS_THRESHOLD
        };
        if flush {
            self.flush_cmds();
        }
    }

    pub(crate) unsafe fn draw_elements_instanced(
        &self,
        mode: u32,
        count: i32,
        element_type: u32,
        offset: i32,
        instance_count: i32,
    ) {
        let flush = {
            let mut cmds = self.cmds.lock();
            cmds.draw_elements_instanced(mode, count, element_type, offset, instance_count);
            cmds.cmds().len() >= crate::web_cmd::FLUSH_WORDS_THRESHOLD
        };
        if flush {
            self.flush_cmds();
        }
    }

    pub(crate) unsafe fn buffer_data_u8_slice(&self, target: u32, bytes: &[u8], usage: u32) {
        if !self.cmds.lock().try_push_buffer_data(target, bytes, usage) {
            self.flush_cmds();
            buffer_data(self.ctx_slot, target, bytes, usage);
        }
    }

    pub(crate) unsafe fn buffer_sub_data_u8_slice(&self, target: u32, offset: i32, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        if !self.cmds.lock().try_push_buffer_sub_data(target, offset, bytes) {
            self.flush_cmds();
            buffer_sub_data(self.ctx_slot, target, offset, bytes);
        }
    }

    creators! {
        create_buffer -> BufferID ("buffer");
        create_vertex_array -> VertexArrayID ("vertex array");
        create_texture -> TextureID ("texture");
        create_sampler -> SamplerID ("sampler");
        create_framebuffer -> FramebufferID ("framebuffer");
        create_renderbuffer -> RenderbufferID ("renderbuffer");
        create_program -> ProgramID ("program");
        #[cfg(feature = "bench")]
        create_query -> QueryID ("query");
    }

    pub(crate) unsafe fn create_shader(&self, shader_type: u32) -> Result<ShaderID, String> {
        slot_result(create_shader(self.ctx_slot, shader_type), ShaderID, "shader")
    }

    direct! {
        pixel_store_i32(p: u32, v: i32) => pixel_store_i32(p, v);
        shader_source(s: ShaderID, src: &str) => shader_source(s.0.get(), src);
        compile_shader(s: ShaderID) => compile_shader(s.0.get());
        attach_shader(p: ProgramID, s: ShaderID) => attach_shader(p.0.get(), s.0.get());
        link_program(p: ProgramID) => link_program(p.0.get());
        get_program_link_status(p: ProgramID) -> bool => get_program_link_status(p.0.get());
        get_shader_compile_status(s: ShaderID) -> bool => get_shader_compile_status(s.0.get());
        get_shader_info_log(s: ShaderID) -> String => get_shader_info_log(s.0.get());
        get_program_info_log(p: ProgramID) -> String => get_program_info_log(p.0.get());
        get_program_parameter_i32(p: ProgramID, param: u32) -> i32 => get_program_parameter_i32(p.0.get(), param);
        get_active_uniform_block_name(p: ProgramID, idx: u32) -> String => get_active_uniform_block_name(p.0.get(), idx);
        get_active_uniform_block_parameter_i32(p: ProgramID, idx: u32, param: u32) -> i32 =>
            get_active_uniform_block_parameter_i32(p.0.get(), idx, param);
        uniform_block_binding(p: ProgramID, idx: u32, binding: u32) => uniform_block_binding(p.0.get(), idx, binding);
        sampler_parameter_i32(s: SamplerID, param: u32, v: i32) => sampler_parameter_i32(s.0.get(), param, v);
        sampler_parameter_f32(s: SamplerID, param: u32, v: f32) => sampler_parameter_f32(s.0.get(), param, v);
    }

    pub(crate) unsafe fn get_uniform_location(&self, program: ProgramID, name: &str) -> Option<UniformLocationID> {
        NonZeroU32::new(get_uniform_location(self.ctx_slot, program.0.get(), name)).map(UniformLocationID)
    }

    pub(crate) unsafe fn get_attrib_location(&self, program: ProgramID, name: &str) -> Option<u32> {
        u32::try_from(get_attrib_location(self.ctx_slot, program.0.get(), name)).ok()
    }

    #[expect(clippy::too_many_arguments, clippy::needless_pass_by_value, reason = "matches native glow::HasContext")]
    pub(crate) unsafe fn tex_image_2d(
        &self,
        target: u32,
        level: i32,
        internal_format: i32,
        width: i32,
        height: i32,
        border: i32,
        format: u32,
        ty: u32,
        pixels: glow::PixelUnpackData<'_>,
    ) {
        self.flush_cmds();
        tex_image_2d_null(self.ctx_slot, target, level, internal_format, width, height, border, format, ty);
        if let glow::PixelUnpackData::Slice(Some(bytes)) = pixels
            && target == glow::TEXTURE_2D
            && level == 0
        {
            tex_sub_image_2d(self.ctx_slot, 0, 0, width, height, format, ty, bytes);
        }
    }

    flushed! {
        delete_buffer(id: BufferID) => delete_buffer(id.0.get());
        delete_vertex_array(id: VertexArrayID) => delete_vertex_array(id.0.get());
        delete_texture(id: TextureID) => delete_texture(id.0.get());
        delete_sampler(id: SamplerID) => delete_sampler(id.0.get());
        delete_framebuffer(id: FramebufferID) => delete_framebuffer(id.0.get());
        delete_renderbuffer(id: RenderbufferID) => delete_renderbuffer(id.0.get());
        delete_shader(id: ShaderID) => delete_shader(id.0.get());
        delete_program(id: ProgramID) => delete_program(id.0.get());
        tex_parameter_i32(t: u32, param: u32, v: i32) => tex_parameter_i32(t, param, v);
        generate_mipmap(t: u32) => generate_mipmap(t);
        #[expect(clippy::too_many_arguments, reason = "matches native glow::HasContext")]
        copy_tex_sub_image_2d(t: u32, lvl: i32, xo: i32, yo: i32, x: i32, y: i32, w: i32, h: i32) =>
            copy_tex_sub_image_2d(t, lvl, xo, yo, x, y, w, h);
        bind_renderbuffer(t: u32, rb: Option<RenderbufferID>) => bind_renderbuffer(t, rb.map_or(0, |id| id.0.get()));
        renderbuffer_storage(t: u32, ifmt: u32, w: i32, h: i32) => renderbuffer_storage(t, ifmt, w, h);
        renderbuffer_storage_multisample(t: u32, s: i32, ifmt: u32, w: i32, h: i32) =>
            renderbuffer_storage_multisample(t, s, ifmt, w, h);
        framebuffer_texture_2d(t: u32, att: u32, tt: u32, tex: Option<TextureID>, lvl: i32) =>
            framebuffer_texture_2d(t, att, tt, tex.map_or(0, |id| id.0.get()), lvl);
        framebuffer_renderbuffer(t: u32, att: u32, rbt: u32, rb: Option<RenderbufferID>) =>
            framebuffer_renderbuffer(t, att, rbt, rb.map_or(0, |id| id.0.get()));
        draw_buffers(bufs: &[u32]) => draw_buffers(bufs);
        read_buffer(src: u32) => read_buffer(src);
        check_framebuffer_status(t: u32) -> u32 => check_framebuffer_status(t);
        get_error() -> u32 => get_error();
        finish() => finish();
        flush() => flush();
        get_parameter_i32(p: u32) -> i32 => get_parameter_i32(p);
        get_parameter_f32(p: u32) -> f32 => get_parameter_f32(p);
        get_parameter_f32_slice(p: u32, out: &mut [f32]) => get_parameter_f32_slice(p, out);
        get_parameter_string(p: u32) -> String => get_parameter_string(p);
        #[cfg(feature = "bench")]
        begin_query(t: u32, q: QueryID) => begin_query(t, q.0.get());
        #[cfg(feature = "bench")]
        end_query(t: u32) => end_query(t);
        #[cfg(feature = "bench")]
        get_query_parameter_u32(q: QueryID, p: u32) -> u32 => get_query_parameter_u32(q.0.get(), p);
        #[cfg(feature = "bench")]
        delete_query(q: QueryID) => delete_query(q.0.get());
    }

    #[cfg(feature = "bench")]
    pub(crate) unsafe fn get_query_parameter_u64(&self, query: QueryID, parameter: u32) -> u64 {
        self.flush_cmds();
        get_query_parameter_u64(self.ctx_slot, query.0.get(), parameter) as u64
    }
}
