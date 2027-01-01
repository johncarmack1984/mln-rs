//! Storage-buffer element windows and uniform buffer upload tracking for OpenGL.

use std::ops::Range;

#[cfg(not(target_family = "wasm"))]
use glow::HasContext;
#[cfg(not(target_family = "wasm"))]
use mln_gfx::gpu::GpuError;
use mln_gfx::gpu::{BufferUsage, Id, IdData};

#[cfg(not(target_family = "wasm"))]
use crate::bytes::Bytes;
#[cfg(target_arch = "wasm32")]
use crate::glow;
use crate::gpu::helpers::buffer_target;
use crate::state::State;
use crate::types::{BufferID, Gl};

/// A storage buffer's bytes. OpenGL ES 3.0 has no storage buffers, so native
/// GL/GLES draws bind one aligned element at a time as a uniform block, while
/// WebGL2 uploads the active element directly as default-block uniforms.
pub(super) struct Elements {
    /// The GL buffer, made by the first draw that reads the elements.
    pub(super) object: Option<BufferID>,
    pub(super) data: Vec<u8>,
    /// The bytes of `data` written since its upload, which the next one
    /// uploads: empty where none were.
    pub(super) dirty: Range<usize>,
    /// The element size and aligned stride the GL buffer holds the elements
    /// for; `None` before the first upload.
    #[cfg(not(target_family = "wasm"))]
    pub(super) layout: Option<(usize, usize)>,
    /// The bytes the GL buffer holds.
    #[cfg(not(target_family = "wasm"))]
    pub(super) capacity: usize,
    /// Monotonic counter incremented whenever `data` changes.
    pub(super) version: u64,
}

impl Elements {
    /// Notes that `data` is to be written at `offset`: false where the bytes
    /// there are `data` already.
    pub(super) fn write(&mut self, offset: usize, data: &[u8]) -> bool {
        let end = offset + data.len();
        if self.data[offset..end] == *data {
            return false;
        }
        self.data[offset..end].copy_from_slice(data);
        self.dirty =
            if self.dirty.is_empty() { offset..end } else { self.dirty.start.min(offset)..self.dirty.end.max(end) };
        self.version = self.version.wrapping_add(1);
        true
    }

    /// The GL buffer that holds the elements, of `element_size` bytes spaced
    /// to `stride`, uploaded where they changed. `gl`'s context is current,
    /// `state` is its state, and `uploads` hands it the bytes. `spaced` is
    /// scratch for spacing elements when `stride > element_size`.
    #[cfg(not(target_family = "wasm"))]
    pub(super) fn upload(
        &mut self,
        (gl, state, uploads): (&Gl, &mut State, Bytes<'_>),
        spaced: &mut Vec<u8>,
        element_size: usize,
        stride: usize,
    ) -> Result<BufferID, GpuError> {
        let layout = Some((element_size, stride));
        if let Some(object) = self.object
            && self.layout == layout
            && self.dirty.is_empty()
        {
            return Ok(object);
        }
        let count = self.data.len() / element_size;
        let unsupported = || GpuError::unsupported(format!("a GL buffer of {count} elements of {element_size} bytes"));
        let size = count.max(1).checked_mul(stride).ok_or_else(unsupported)?;
        let gl_size = i32::try_from(size).map_err(|_| unsupported())?;
        let allocate = self.object.is_none() || self.capacity < size;
        // Bytes past the last whole element are no element's. New storage
        // starts undefined on OpenGL ES, and writes of the bytes `data`
        // holds already mark nothing, so new storage and a new layout take
        // every element; otherwise only the bytes written since the last
        // upload change.
        let whole = count * element_size;
        let range = if allocate || self.layout != layout {
            0..whole
        } else {
            self.dirty.start.min(whole)..self.dirty.end.min(whole)
        };
        let object = match self.object {
            Some(object) => object,
            // SAFETY: the context is current.
            None => unsafe { gl.create_buffer() }.map_err(GpuError::invalid)?,
        };
        // The written elements, at the aligned stride.
        let (offset, bytes): (usize, &[u8]) = if stride == element_size {
            (range.start, &self.data[range])
        } else {
            let first = range.start / element_size;
            let elements = &self.data[first * element_size..range.end.next_multiple_of(element_size).min(whole)];
            let len = elements.len() / element_size * stride;
            if spaced.len() < len {
                spaced.resize(len, 0);
            }
            // The bytes between elements are never read.
            let spaced = &mut spaced[..len];
            for (target, source) in spaced.chunks_exact_mut(stride).zip(elements.chunks_exact(element_size)) {
                target[..element_size].copy_from_slice(source);
            }
            (first * stride, spaced)
        };
        // SAFETY: the buffer is alive, or new, and holds the bytes written,
        // whose offset fits the size. Where its storage is replaced, the
        // cached bindings of it are forgotten.
        unsafe {
            gl.bind_buffer(glow::UNIFORM_BUFFER, Some(object));
            if allocate {
                state.forget_uniform_buffer(object);
                gl.buffer_data_size(glow::UNIFORM_BUFFER, gl_size, glow::DYNAMIC_DRAW);
                self.capacity = size;
            }
            if !bytes.is_empty() {
                uploads.buffer_sub_data(glow::UNIFORM_BUFFER, offset as i32, bytes);
            }
        }
        self.object = Some(object);
        self.dirty = 0..0;
        self.layout = layout;
        Ok(object)
    }
}

/// The key of a storage buffer's [`Elements`] in [`GlGpu::elements`].
#[derive(Clone, Copy)]
pub(super) struct ElementsId(IdData);

impl Id for ElementsId {
    const KIND: &'static str = "buffer";

    fn from_data(data: IdData) -> ElementsId {
        ElementsId(data)
    }

    fn data(self) -> IdData {
        self.0
    }
}

/// What a buffer is to GL.
#[derive(Clone, Copy)]
pub(super) enum BufferObject {
    /// A GL buffer.
    Buffer(BufferID),
    /// A uniform buffer kept only in CPU memory (used when blocks are uploaded
    /// as default-block uniforms instead of UBOs).
    CpuUniform,
    /// A storage buffer's elements in [`GlGpu::elements`], which draws
    /// upload.
    Elements(ElementsId),
}

pub(super) struct Buffer {
    pub(super) object: BufferObject,
    pub(super) usage: BufferUsage,
    pub(super) size: u64,
    /// Whether GL storage has been allocated for a [`BufferObject::Buffer`]
    /// via `bufferData`. Deferred from `create_buffer` so a full first write
    /// allocates and uploads in a single `bufferData` call.
    pub(super) allocated: bool,
    /// A uniform buffer's bytes that GL holds, of `uploaded`, so that a
    /// write of the bytes it holds already skips the upload.
    pub(super) contents: Vec<u8>,
    /// The bytes of `contents` that were uploaded, empty for another
    /// buffer.
    pub(super) uploaded: Range<usize>,
    /// Monotonic counter incremented whenever `contents` changes.
    pub(super) version: u64,
}

impl Buffer {
    /// Allocates GL storage for an unwritten [`BufferObject::Buffer`] before a
    /// draw binds it.
    ///
    /// # Safety
    ///
    /// The context is current and binding to `buffer_target(self.usage)` is
    /// safe (for `BufferUsage::Index`, the intended VAO is already bound).
    pub(super) unsafe fn ensure_allocated(&mut self, gl: &Gl, state: &mut State) {
        #[cfg(target_family = "wasm")]
        let _ = state;
        if self.allocated {
            return;
        }
        if let BufferObject::Buffer(object) = self.object {
            let target = buffer_target(self.usage);
            // SAFETY: caller's preconditions; `self.size` fits in `i32` (validated at creation).
            unsafe {
                gl.bind_buffer(target, Some(object));
                gl.buffer_data_size(target, self.size as i32, glow::DYNAMIC_DRAW);
            }
            #[cfg(not(target_family = "wasm"))]
            if self.usage == BufferUsage::Uniform {
                state.forget_uniform_buffer(object);
            }
            self.allocated = true;
        }
    }

    /// Notes that `data` is to be written at `offset` of a uniform buffer:
    /// false where GL holds those bytes there already.
    pub(super) fn write_uniform(&mut self, offset: usize, data: &[u8]) -> bool {
        let end = offset + data.len();
        let uploaded = &self.uploaded;
        if uploaded.start <= offset && end <= uploaded.end && self.contents[offset..end] == *data {
            return false;
        }
        self.contents[offset..end].copy_from_slice(data);
        // The bytes known stay one range: the write's, joined to those it
        // touches.
        self.uploaded = if uploaded.is_empty() || end < uploaded.start || uploaded.end < offset {
            offset..end
        } else {
            uploaded.start.min(offset)..uploaded.end.max(end)
        };
        self.version = self.version.wrapping_add(1);
        true
    }
}
