//! Pure command-stream encoder for batching WebGL2 calls into a flat
//! `Vec<u32>` command buffer and `Vec<u8>` data buffer.
//!
//! Kept target-independent so unit tests verify every opcode layout natively.

#[cfg(target_arch = "wasm32")]
use crate::glow;

/// Command stream opcodes decoded by `exec_cmds` in `src/gl.js`.
#[cfg_attr(
    not(target_family = "wasm"),
    expect(dead_code, reason = "only used on wasm; native tests check key encodings")
)]
pub(crate) mod op {
    pub(crate) const USE_PROGRAM: u32 = 0;
    pub(crate) const BIND_VAO: u32 = 1;
    pub(crate) const BIND_BUFFER: u32 = 2;
    pub(crate) const BIND_BUFFER_RANGE: u32 = 3;
    pub(crate) const UNIFORM_1I: u32 = 4;
    pub(crate) const ACTIVE_TEXTURE: u32 = 5;
    pub(crate) const BIND_TEXTURE: u32 = 6;
    pub(crate) const BIND_TEX_2D: u32 = 7;
    pub(crate) const BIND_SAMPLER: u32 = 8;
    pub(crate) const DRAW_ELEMENTS: u32 = 9;
    pub(crate) const DRAW_ELEMENTS_INSTANCED: u32 = 10;
    pub(crate) const ENABLE: u32 = 11;
    pub(crate) const DISABLE: u32 = 12;
    pub(crate) const DEPTH_FUNC: u32 = 13;
    pub(crate) const DEPTH_MASK: u32 = 14;
    pub(crate) const DEPTH_RANGE: u32 = 15;
    pub(crate) const STENCIL_FUNC: u32 = 16;
    pub(crate) const STENCIL_OP: u32 = 17;
    pub(crate) const STENCIL_MASK: u32 = 18;
    pub(crate) const BLEND_COLOR: u32 = 19;
    pub(crate) const BLEND_EQUATION: u32 = 20;
    pub(crate) const BLEND_FUNC: u32 = 21;
    pub(crate) const COLOR_MASK: u32 = 22;
    pub(crate) const CULL_FACE: u32 = 23;
    pub(crate) const FRONT_FACE: u32 = 24;
    pub(crate) const LINE_WIDTH: u32 = 25;
    pub(crate) const VIEWPORT: u32 = 26;
    pub(crate) const SCISSOR: u32 = 27;
    pub(crate) const BIND_FRAMEBUFFER: u32 = 28;
    pub(crate) const CLEAR_COLOR: u32 = 29;
    pub(crate) const CLEAR_DEPTH: u32 = 30;
    pub(crate) const CLEAR_STENCIL: u32 = 31;
    pub(crate) const CLEAR: u32 = 32;
    pub(crate) const BUFFER_DATA_SIZE: u32 = 33;
    pub(crate) const BUFFER_SUB_DATA: u32 = 34;
    pub(crate) const INVALIDATE_FRAMEBUFFER: u32 = 35;
    pub(crate) const BLIT_FRAMEBUFFER: u32 = 36;
    pub(crate) const ENABLE_VERTEX_ATTRIB_ARRAY: u32 = 37;
    pub(crate) const VERTEX_ATTRIB_POINTER: u32 = 38;
    pub(crate) const VERTEX_ATTRIB_DIVISOR: u32 = 39;
    pub(crate) const UNIFORM_1UI: u32 = 40;
    pub(crate) const UNIFORM_1F: u32 = 41;
    pub(crate) const UNIFORM_2F: u32 = 42;
    pub(crate) const UNIFORM_3F: u32 = 43;
    pub(crate) const UNIFORM_4FV: u32 = 44;
    pub(crate) const UNIFORM_4UI: u32 = 45;
    pub(crate) const UNIFORM_MAT4: u32 = 46;
    pub(crate) const BUFFER_DATA: u32 = 47;
    pub(crate) const UNIFORM_4F: u32 = 48;
}

/// Largest single `bufferSubData` payload copied into the inline byte buffer;
/// larger uploads flush and pass the caller's slice directly to avoid copying.
pub(crate) const MAX_INLINE_BUFFER_BYTES: usize = 64 * 1024;

/// Maximum total bytes queued in [`CmdBuf::data`] before forcing a flush.
pub(crate) const MAX_DATA_BUF_BYTES: usize = 512 * 1024;

/// Command-word threshold at which draw calls flush mid-pass so the browser's
/// GPU process overlaps rasterization with the rest of CPU pass encoding.
#[cfg(target_family = "wasm")]
pub(crate) const FLUSH_WORDS_THRESHOLD: usize = 4096;

/// Queued WebGL2 draw/state/upload commands awaiting a single Wasm->JS flush.
#[derive(Default)]
pub(crate) struct CmdBuf {
    cmds: Vec<u32>,
    data: Vec<u8>,
    /// Index in `cmds` of an immediately preceding `ACTIVE_TEXTURE` opcode, so
    /// a following `bind_texture(TEXTURE_2D, ...)` fuses into `BIND_TEX_2D`.
    last_active_tex_pos: Option<usize>,
}

macro_rules! push_cmds {
    ($( $(#[$meta:meta])* $name:ident ( $($arg:ident : $ty:ty),* ) => [$($word:expr),+]; )*) => {
        $(
            $(#[$meta])*
            pub(crate) fn $name(&mut self, $($arg: $ty),*) {
                self.push_words([$($word),+]);
            }
        )*
    };
}

#[cfg_attr(
    not(target_family = "wasm"),
    expect(dead_code, reason = "only used on wasm; native tests check key encodings")
)]
impl CmdBuf {
    pub(crate) fn is_empty(&self) -> bool {
        self.cmds.is_empty()
    }

    pub(crate) fn cmds(&self) -> &[u32] {
        &self.cmds
    }

    pub(crate) fn data(&self) -> &[u8] {
        &self.data
    }

    pub(crate) fn clear(&mut self) {
        self.cmds.clear();
        self.data.clear();
        self.last_active_tex_pos = None;
    }

    fn push_words<const N: usize>(&mut self, words: [u32; N]) {
        self.last_active_tex_pos = None;
        self.cmds.extend_from_slice(&words);
    }

    push_cmds! {
        use_program(slot: u32) => [op::USE_PROGRAM, slot];
        bind_vertex_array(slot: u32) => [op::BIND_VAO, slot];
        bind_buffer(target: u32, slot: u32) => [op::BIND_BUFFER, target, slot];
        bind_buffer_range(target: u32, index: u32, slot: u32, offset: i32, size: i32) =>
            [op::BIND_BUFFER_RANGE, target, index, slot, offset as u32, size as u32];
        uniform_1_i32(slot: u32, value: i32) => [op::UNIFORM_1I, slot, value as u32];
        uniform_1_u32(slot: u32, value: u32) => [op::UNIFORM_1UI, slot, value];
        uniform_1_f32(slot: u32, x: f32) => [op::UNIFORM_1F, slot, x.to_bits()];
        uniform_2_f32(slot: u32, x: f32, y: f32) => [op::UNIFORM_2F, slot, x.to_bits(), y.to_bits()];
        uniform_3_f32(slot: u32, x: f32, y: f32, z: f32) => [op::UNIFORM_3F, slot, x.to_bits(), y.to_bits(), z.to_bits()];
        uniform_4_f32(slot: u32, x: f32, y: f32, z: f32, w: f32) =>
            [op::UNIFORM_4F, slot, x.to_bits(), y.to_bits(), z.to_bits(), w.to_bits()];
        uniform_4_u32(slot: u32, x: u32, y: u32, z: u32, w: u32) => [op::UNIFORM_4UI, slot, x, y, z, w];
        bind_sampler(unit: u32, slot: u32) => [op::BIND_SAMPLER, unit, slot];
        draw_elements(mode: u32, count: i32, ty: u32, offset: i32) =>
            [op::DRAW_ELEMENTS, mode, count as u32, ty, offset as u32];
        draw_elements_instanced(mode: u32, count: i32, ty: u32, offset: i32, instances: i32) =>
            [op::DRAW_ELEMENTS_INSTANCED, mode, count as u32, ty, offset as u32, instances as u32];
        enable(cap: u32) => [op::ENABLE, cap];
        disable(cap: u32) => [op::DISABLE, cap];
        depth_func(func: u32) => [op::DEPTH_FUNC, func];
        depth_mask(write: bool) => [op::DEPTH_MASK, u32::from(write)];
        depth_range(near: f64, far: f64) => [op::DEPTH_RANGE, (near as f32).to_bits(), (far as f32).to_bits()];
        stencil_func(func: u32, ref_: i32, mask: u32) => [op::STENCIL_FUNC, func, ref_ as u32, mask];
        stencil_op(fail: u32, zfail: u32, zpass: u32) => [op::STENCIL_OP, fail, zfail, zpass];
        stencil_mask(mask: u32) => [op::STENCIL_MASK, mask];
        blend_color(r: f32, g: f32, b: f32, a: f32) =>
            [op::BLEND_COLOR, r.to_bits(), g.to_bits(), b.to_bits(), a.to_bits()];
        blend_equation(mode: u32) => [op::BLEND_EQUATION, mode];
        blend_func(src: u32, dst: u32) => [op::BLEND_FUNC, src, dst];
        cull_face(mode: u32) => [op::CULL_FACE, mode];
        front_face(mode: u32) => [op::FRONT_FACE, mode];
        line_width(width: f32) => [op::LINE_WIDTH, width.to_bits()];
        viewport(x: i32, y: i32, w: i32, h: i32) => [op::VIEWPORT, x as u32, y as u32, w as u32, h as u32];
        scissor(x: i32, y: i32, w: i32, h: i32) => [op::SCISSOR, x as u32, y as u32, w as u32, h as u32];
        bind_framebuffer(target: u32, slot: u32) => [op::BIND_FRAMEBUFFER, target, slot];
        clear_color(r: f32, g: f32, b: f32, a: f32) =>
            [op::CLEAR_COLOR, r.to_bits(), g.to_bits(), b.to_bits(), a.to_bits()];
        clear_depth(depth: f64) => [op::CLEAR_DEPTH, (depth as f32).to_bits()];
        clear_stencil(stencil: i32) => [op::CLEAR_STENCIL, stencil as u32];
        clear_buffers(mask: u32) => [op::CLEAR, mask];
        buffer_data_size(target: u32, size: i32, usage: u32) =>
            [op::BUFFER_DATA_SIZE, target, size as u32, usage];
        #[expect(clippy::too_many_arguments, reason = "matches glBlitFramebuffer's 10 parameters")]
        blit_framebuffer(sx0: i32, sy0: i32, sx1: i32, sy1: i32, dx0: i32, dy0: i32, dx1: i32, dy1: i32, mask: u32, filter: u32) =>
            [op::BLIT_FRAMEBUFFER, sx0 as u32, sy0 as u32, sx1 as u32, sy1 as u32, dx0 as u32, dy0 as u32, dx1 as u32, dy1 as u32, mask, filter];
        enable_vertex_attrib_array(index: u32) => [op::ENABLE_VERTEX_ATTRIB_ARRAY, index];
        vertex_attrib_pointer_f32(index: u32, size: i32, ty: u32, norm: bool, stride: i32, offset: i32) =>
            [op::VERTEX_ATTRIB_POINTER, index, size as u32, ty, u32::from(norm), stride as u32, offset as u32];
        vertex_attrib_divisor(index: u32, divisor: u32) => [op::VERTEX_ATTRIB_DIVISOR, index, divisor];
    }

    pub(crate) fn active_texture(&mut self, unit_enum: u32) {
        let pos = self.cmds.len();
        self.cmds.extend_from_slice(&[op::ACTIVE_TEXTURE, unit_enum]);
        self.last_active_tex_pos = Some(pos);
    }

    pub(crate) fn bind_texture(&mut self, target: u32, texture_slot: u32) {
        if target == glow::TEXTURE_2D
            && let Some(pos) = self.last_active_tex_pos.take()
            && let Some(slot) = self.cmds.get_mut(pos)
        {
            *slot = op::BIND_TEX_2D;
            self.cmds.push(texture_slot);
            return;
        }
        self.push_words([op::BIND_TEXTURE, target, texture_slot]);
    }

    pub(crate) fn color_mask(&mut self, r: bool, g: bool, b: bool, a: bool) {
        let mask = u32::from(r) | (u32::from(g) << 1) | (u32::from(b) << 2) | (u32::from(a) << 3);
        self.push_words([op::COLOR_MASK, mask]);
    }

    /// Queues a `bufferData` upload when `bytes` fits within the inline budget;
    /// returns `false` without mutating the buffer if the caller must flush and
    /// upload directly.
    ///
    /// Empty slices emit `BUFFER_DATA_SIZE` with length `0` because WebGL2
    /// interprets `length === 0` in 5-argument `bufferData` as "until the end
    /// of the source array".
    pub(crate) fn try_push_buffer_data(&mut self, target: u32, bytes: &[u8], usage: u32) -> bool {
        if bytes.is_empty() {
            self.buffer_data_size(target, 0, usage);
            return true;
        }
        if bytes.len() > MAX_INLINE_BUFFER_BYTES || self.data.len().saturating_add(bytes.len()) > MAX_DATA_BUF_BYTES {
            return false;
        }
        let src_offset = self.data.len() as u32;
        self.data.extend_from_slice(bytes);
        self.push_words([op::BUFFER_DATA, target, usage, src_offset, bytes.len() as u32]);
        true
    }

    /// Queues a `bufferSubData` upload when `bytes` fits within the inline
    /// budget; returns `false` without mutating the buffer if the caller must
    /// flush and upload directly.
    ///
    /// Empty slices are a no-op and return `true` because WebGL2 interprets
    /// `length === 0` in 5-argument `bufferSubData` as "until the end of the
    /// source array".
    pub(crate) fn try_push_buffer_sub_data(&mut self, target: u32, offset: i32, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return true;
        }
        if bytes.len() > MAX_INLINE_BUFFER_BYTES || self.data.len().saturating_add(bytes.len()) > MAX_DATA_BUF_BYTES {
            return false;
        }
        let src_offset = self.data.len() as u32;
        self.data.extend_from_slice(bytes);
        self.push_words([op::BUFFER_SUB_DATA, target, offset as u32, src_offset, bytes.len() as u32]);
        true
    }

    pub(crate) fn uniform_4_f32_slice(&mut self, slot: u32, values: &[f32]) {
        if values.is_empty() {
            return;
        }
        self.last_active_tex_pos = None;
        self.cmds.reserve(3 + values.len());
        self.cmds.extend_from_slice(&[op::UNIFORM_4FV, slot, values.len() as u32]);
        self.cmds.extend_from_slice(bytemuck::cast_slice::<f32, u32>(values));
    }

    pub(crate) fn uniform_matrix_4_f32_slice(&mut self, slot: u32, values: &[f32]) {
        let Some(mat) = values.get(..16) else {
            return;
        };
        self.last_active_tex_pos = None;
        self.cmds.reserve(2 + 16);
        self.cmds.extend_from_slice(&[op::UNIFORM_MAT4, slot]);
        self.cmds.extend_from_slice(bytemuck::cast_slice::<f32, u32>(mat));
    }

    pub(crate) fn invalidate_framebuffer(&mut self, target: u32, attachments: &[u32]) {
        self.last_active_tex_pos = None;
        self.cmds.reserve(3 + attachments.len());
        self.cmds.extend_from_slice(&[op::INVALIDATE_FRAMEBUFFER, target, attachments.len() as u32]);
        self.cmds.extend_from_slice(attachments);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuses_only_adjacent_2d_texture_binds() {
        let mut buf = CmdBuf::default();
        buf.active_texture(glow::TEXTURE0 + 2);
        buf.bind_texture(glow::TEXTURE_2D, 7);
        assert_eq!(buf.cmds(), &[op::BIND_TEX_2D, glow::TEXTURE0 + 2, 7]);

        buf.clear();
        buf.active_texture(glow::TEXTURE0);
        buf.enable(glow::BLEND);
        buf.bind_texture(glow::TEXTURE_2D, 3);
        assert_eq!(
            buf.cmds(),
            &[op::ACTIVE_TEXTURE, glow::TEXTURE0, op::ENABLE, glow::BLEND, op::BIND_TEXTURE, glow::TEXTURE_2D, 3]
        );

        buf.clear();
        buf.active_texture(glow::TEXTURE0 + 1);
        buf.bind_texture(crate::state::TEXTURE_EXTERNAL_OES, 9);
        assert_eq!(
            buf.cmds(),
            &[op::ACTIVE_TEXTURE, glow::TEXTURE0 + 1, op::BIND_TEXTURE, crate::state::TEXTURE_EXTERNAL_OES, 9]
        );
    }

    #[test]
    fn encodes_signed_float_bitmask_and_variable_length_commands() {
        let mut buf = CmdBuf::default();
        buf.uniform_1_i32(4, -12);
        buf.uniform_1_u32(5, 42);
        buf.uniform_1_f32(6, 1.5);
        buf.uniform_2_f32(7, 2.0, -3.0);
        buf.uniform_3_f32(8, 0.5, 0.25, 0.75);
        buf.uniform_4_f32(12, 1.0, 2.0, 3.0, 4.0);
        buf.uniform_4_f32_slice(9, &[1.0, 2.0, 3.0, 4.0]);
        buf.uniform_4_u32(10, 10, 20, 30, 40);
        buf.uniform_matrix_4_f32_slice(11, &[1.0; 16]);
        buf.viewport(-10, -20, 640, 480);
        buf.depth_range(0.125, 0.875);
        buf.color_mask(true, false, true, false);
        buf.invalidate_framebuffer(glow::FRAMEBUFFER, &[glow::DEPTH_ATTACHMENT, glow::STENCIL_ATTACHMENT]);
        buf.draw_elements_instanced(glow::TRIANGLE_STRIP, 6, glow::UNSIGNED_SHORT, 0, 4);

        let mut expected = vec![
            op::UNIFORM_1I,
            4,
            (-12i32) as u32,
            op::UNIFORM_1UI,
            5,
            42,
            op::UNIFORM_1F,
            6,
            1.5f32.to_bits(),
            op::UNIFORM_2F,
            7,
            2.0f32.to_bits(),
            (-3.0f32).to_bits(),
            op::UNIFORM_3F,
            8,
            0.5f32.to_bits(),
            0.25f32.to_bits(),
            0.75f32.to_bits(),
            op::UNIFORM_4F,
            12,
            1.0f32.to_bits(),
            2.0f32.to_bits(),
            3.0f32.to_bits(),
            4.0f32.to_bits(),
            op::UNIFORM_4FV,
            9,
            4,
            1.0f32.to_bits(),
            2.0f32.to_bits(),
            3.0f32.to_bits(),
            4.0f32.to_bits(),
            op::UNIFORM_4UI,
            10,
            10,
            20,
            30,
            40,
            op::UNIFORM_MAT4,
            11,
        ];
        expected.extend([1.0f32.to_bits(); 16]);
        expected.extend([
            op::VIEWPORT,
            (-10i32) as u32,
            (-20i32) as u32,
            640,
            480,
            op::DEPTH_RANGE,
            0.125f32.to_bits(),
            0.875f32.to_bits(),
            op::COLOR_MASK,
            0b0101,
            op::INVALIDATE_FRAMEBUFFER,
            glow::FRAMEBUFFER,
            2,
            glow::DEPTH_ATTACHMENT,
            glow::STENCIL_ATTACHMENT,
            op::DRAW_ELEMENTS_INSTANCED,
            glow::TRIANGLE_STRIP,
            6,
            glow::UNSIGNED_SHORT,
            0,
            4,
        ]);
        assert_eq!(buf.cmds(), expected.as_slice());
    }

    #[test]
    fn buffer_sub_data_tracks_offsets_skips_empty_and_rejects_oversized() {
        let mut buf = CmdBuf::default();
        assert!(buf.try_push_buffer_sub_data(glow::UNIFORM_BUFFER, 0, &[]));
        assert!(buf.is_empty());

        assert!(buf.try_push_buffer_sub_data(glow::UNIFORM_BUFFER, 16, &[1, 2, 3, 4]));
        assert!(buf.try_push_buffer_sub_data(glow::ARRAY_BUFFER, 32, &[5, 6]));
        assert_eq!(
            buf.cmds(),
            &[op::BUFFER_SUB_DATA, glow::UNIFORM_BUFFER, 16, 0, 4, op::BUFFER_SUB_DATA, glow::ARRAY_BUFFER, 32, 4, 2]
        );
        assert_eq!(buf.data(), &[1, 2, 3, 4, 5, 6]);

        let oversized = vec![0u8; MAX_INLINE_BUFFER_BYTES + 1];
        assert!(!buf.try_push_buffer_sub_data(glow::ARRAY_BUFFER, 0, &oversized));
        assert_eq!(buf.data(), &[1, 2, 3, 4, 5, 6]);

        buf.clear();
        let chunk = vec![0xAB; MAX_INLINE_BUFFER_BYTES];
        for _ in 0..(MAX_DATA_BUF_BYTES / MAX_INLINE_BUFFER_BYTES) {
            assert!(buf.try_push_buffer_sub_data(glow::UNIFORM_BUFFER, 0, &chunk));
        }
        let cmds_len = buf.cmds().len();
        assert!(!buf.try_push_buffer_sub_data(glow::UNIFORM_BUFFER, 0, &[1]));
        assert_eq!(buf.cmds().len(), cmds_len);
        assert_eq!(buf.data().len(), MAX_DATA_BUF_BYTES);
    }

    #[test]
    fn buffer_data_handles_empty_inline_and_oversized_payloads() {
        let mut buf = CmdBuf::default();
        assert!(buf.try_push_buffer_data(glow::ARRAY_BUFFER, &[], glow::STATIC_DRAW));
        assert_eq!(buf.cmds(), &[op::BUFFER_DATA_SIZE, glow::ARRAY_BUFFER, 0, glow::STATIC_DRAW]);
        assert_eq!(buf.data(), &[0u8; 0]);

        buf.clear();
        assert!(buf.try_push_buffer_data(glow::ARRAY_BUFFER, &[1, 2, 3, 4], glow::STATIC_DRAW));
        assert!(buf.try_push_buffer_data(glow::ELEMENT_ARRAY_BUFFER, &[5, 6], glow::STATIC_DRAW));
        assert_eq!(
            buf.cmds(),
            &[
                op::BUFFER_DATA,
                glow::ARRAY_BUFFER,
                glow::STATIC_DRAW,
                0,
                4,
                op::BUFFER_DATA,
                glow::ELEMENT_ARRAY_BUFFER,
                glow::STATIC_DRAW,
                4,
                2,
            ]
        );
        assert_eq!(buf.data(), &[1, 2, 3, 4, 5, 6]);

        let oversized = vec![0u8; MAX_INLINE_BUFFER_BYTES + 1];
        assert!(!buf.try_push_buffer_data(glow::ARRAY_BUFFER, &oversized, glow::STATIC_DRAW));
        assert_eq!(buf.data(), &[1, 2, 3, 4, 5, 6]);
    }
}
