// The calls that hand GL bytes of the process's memory, or have it fill
// them.
//
// In the browser, WebGL takes the bytes as a typed array, a view of the wasm
// instance's memory, which the memory's growth detaches. The browser calls go
// through `WebGl`'s slice-based JS bindings, which build the view inside the
// single JS call that hands it to WebGL (or copy small `bufferSubData` writes
// into the batched command stream's byte buffer).

#[cfg(not(target_family = "wasm"))]
use glow::HasContext;

use crate::types::Gl;

/// What hands a context bytes: its GL functions (`glow::Context` natively, or
/// the batched [`WebGl`](crate::web_gl::WebGl) in the browser).
#[derive(Clone, Copy)]
pub(crate) struct Bytes<'a> {
    gl: &'a Gl,
}

#[cfg(not(target_family = "wasm"))]
impl<'a> Bytes<'a> {
    pub(crate) fn new(gl: &'a Gl) -> Bytes<'a> {
        Bytes { gl }
    }

    /// `glBufferData` of `bytes` with `usage`.
    ///
    /// # Safety
    ///
    /// The context is current, with a buffer bound to `target`.
    pub(crate) unsafe fn buffer_data(self, target: u32, bytes: &[u8], usage: u32) {
        // SAFETY: the caller's.
        unsafe { self.gl.buffer_data_u8_slice(target, bytes, usage) };
    }

    /// `glBufferSubData` of `bytes`, from `offset`.
    ///
    /// # Safety
    ///
    /// The context is current, with a buffer bound to `target` that holds
    /// the bytes written.
    pub(crate) unsafe fn buffer_sub_data(self, target: u32, offset: i32, bytes: &[u8]) {
        // SAFETY: the caller's.
        unsafe { self.gl.buffer_sub_data_u8_slice(target, offset, bytes) };
    }

    /// `glTexSubImage2D` of level 0 of the 2D texture bound to the active
    /// unit: `bytes` are the texels of `format` and `kind` of the `width` x
    /// `height` region at `x`, `y`.
    ///
    /// # Safety
    ///
    /// The context is current, and `bytes` holds the region's texels, which
    /// are inside the texture.
    pub(crate) unsafe fn tex_sub_image_2d(self, [x, y, width, height]: [i32; 4], format: u32, kind: u32, bytes: &[u8]) {
        let texels = glow::PixelUnpackData::Slice(Some(bytes));
        // SAFETY: the caller's.
        unsafe { self.gl.tex_sub_image_2d(glow::TEXTURE_2D, 0, x, y, width, height, format, kind, texels) };
    }

    /// `glReadPixels` of the `width` x `height` region at `x`, `y` of the
    /// bound framebuffer, as RGBA bytes into `pixels`.
    ///
    /// # Safety
    ///
    /// The context is current, and `pixels` holds the region's texels as
    /// the pack alignment lays them out.
    pub(crate) unsafe fn read_pixels(self, [x, y, width, height]: [i32; 4], pixels: &mut [u8]) {
        let texels = glow::PixelPackData::Slice(Some(pixels));
        // SAFETY: the caller's.
        unsafe { self.gl.read_pixels(x, y, width, height, glow::RGBA, glow::UNSIGNED_BYTE, texels) };
    }
}

#[cfg(target_family = "wasm")]
impl<'a> Bytes<'a> {
    pub(crate) fn new(gl: &'a Gl) -> Bytes<'a> {
        Bytes { gl }
    }

    /// `bufferData` of `bytes` with `usage`, batched into the command buffer's
    /// byte stream for small uploads and flushed directly for large ones.
    ///
    /// # Safety
    ///
    /// None in the browser: the signature is the native one.
    pub(crate) unsafe fn buffer_data(self, target: u32, bytes: &[u8], usage: u32) {
        // SAFETY: the caller's.
        unsafe { self.gl.buffer_data_u8_slice(target, bytes, usage) };
    }

    /// `bufferSubData` of `bytes`, from `offset`, batched into the command
    /// buffer's byte stream for small uploads and flushed directly for large
    /// ones.
    ///
    /// # Safety
    ///
    /// None in the browser: the signature is the native one.
    pub(crate) unsafe fn buffer_sub_data(self, target: u32, offset: i32, bytes: &[u8]) {
        // SAFETY: the caller's.
        unsafe { self.gl.buffer_sub_data_u8_slice(target, offset, bytes) };
    }

    /// `texSubImage2D` of level 0 of the 2D texture bound to the active
    /// unit: `bytes` are the texels of `format` and `kind` of the `width` x
    /// `height` region at `x`, `y`.
    ///
    /// # Safety
    ///
    /// None in the browser: the signature is the native one.
    pub(crate) unsafe fn tex_sub_image_2d(self, rect: [i32; 4], format: u32, kind: u32, bytes: &[u8]) {
        self.gl.tex_sub_image_2d_raw(rect, format, kind, bytes);
    }

    /// `readPixels` of the `width` x `height` region at `x`, `y` of the
    /// bound framebuffer, as RGBA bytes into `pixels`.
    ///
    /// # Safety
    ///
    /// None in the browser: the signature is the native one.
    pub(crate) unsafe fn read_pixels(self, rect: [i32; 4], pixels: &mut [u8]) {
        self.gl.read_pixels_rgba(rect, pixels);
    }
}
