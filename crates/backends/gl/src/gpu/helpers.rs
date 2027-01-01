//! OpenGL format conversions, fixed-function state application, and readback helpers.

use std::ops::RangeInclusive;

#[cfg(not(target_family = "wasm"))]
use glow::HasContext;
use mln_gfx::color_mode::ColorMode;
use mln_gfx::depth_mode::DepthMode;
use mln_gfx::gpu::{
    BufferUsage, DepthState, DepthStencilAttachment, DrawOffsets, DynamicState, GpuError, LoadOp, StencilState,
    StoreOp, TextureFormat, TextureRegion, VertexStep,
};
use mln_gfx::stencil_mode::StencilMode;
use mln_gfx::types::DepthMaskType;

use super::{AttributePointer, Geometry, OpenPass, Pipeline, Program};
use crate::bytes::Bytes;
use crate::enums;
#[cfg(target_arch = "wasm32")]
use crate::glow;
use crate::state::State;
use crate::types::{BufferID, FramebufferID, Gl, ProgramID};

/// The internal format, format and type, or `None` for a format OpenGL ES 3.0 lacks.
pub(super) fn texture_format(format: TextureFormat) -> Option<(u32, u32, u32)> {
    Some(match format {
        TextureFormat::R8Unorm => (glow::R8, glow::RED, glow::UNSIGNED_BYTE),
        TextureFormat::Rg8Unorm => (glow::RG8, glow::RG, glow::UNSIGNED_BYTE),
        TextureFormat::R16Float => (glow::R16F, glow::RED, glow::HALF_FLOAT),
        TextureFormat::R32Float => (glow::R32F, glow::RED, glow::FLOAT),
        TextureFormat::Rgba8Unorm => (glow::RGBA8, glow::RGBA, glow::UNSIGNED_BYTE),
        TextureFormat::Rgba8UnormSrgb => (glow::SRGB8_ALPHA8, glow::RGBA, glow::UNSIGNED_BYTE),
        TextureFormat::Rgb10a2Unorm => (glow::RGB10_A2, glow::RGBA, glow::UNSIGNED_INT_2_10_10_10_REV),
        TextureFormat::Rgba16Float => (glow::RGBA16F, glow::RGBA, glow::HALF_FLOAT),
        TextureFormat::Rgba32Float => (glow::RGBA32F, glow::RGBA, glow::FLOAT),
        TextureFormat::Depth16Unorm => (glow::DEPTH_COMPONENT16, glow::DEPTH_COMPONENT, glow::UNSIGNED_SHORT),
        TextureFormat::Depth32Float => (glow::DEPTH_COMPONENT32F, glow::DEPTH_COMPONENT, glow::FLOAT),
        TextureFormat::Depth24PlusStencil8 => (glow::DEPTH24_STENCIL8, glow::DEPTH_STENCIL, glow::UNSIGNED_INT_24_8),
        TextureFormat::Depth32FloatStencil8 => {
            (glow::DEPTH32F_STENCIL8, glow::DEPTH_STENCIL, glow::FLOAT_32_UNSIGNED_INT_24_8_REV)
        }
        TextureFormat::Bgra8Unorm | TextureFormat::Bgra8UnormSrgb => return None,
    })
}

/// The GL buffer target a buffer of `usage` binds to.
pub(super) fn buffer_target(usage: BufferUsage) -> u32 {
    match usage {
        BufferUsage::Vertex => glow::ARRAY_BUFFER,
        BufferUsage::Index => glow::ELEMENT_ARRAY_BUFFER,
        BufferUsage::Uniform | BufferUsage::Storage => glow::UNIFORM_BUFFER,
    }
}

/// The major and minor version of the Mesa that `vendor_info`, what
/// `GL_VERSION` says after its version number, names, as in
/// `(Core Profile) Mesa 25.1.0`.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn mesa_version(vendor_info: &str) -> Option<(u32, u32)> {
    let mut numbers = vendor_info.split_once("Mesa ")?.1.split(|c: char| !c.is_ascii_digit());
    Some((numbers.next()?.parse().ok()?, numbers.next()?.parse().ok()?))
}

/// The attachments of `framebuffer`, the default framebuffer where `None`,
/// that `attachment`, of a format with stencil where `has_stencil`,
/// discards when its pass ends: those it doesn't store, but where
/// `keeps_loaded` only those of them it clears.
pub(super) fn discarded_attachments(
    framebuffer: Option<FramebufferID>,
    attachment: DepthStencilAttachment,
    has_stencil: bool,
    keeps_loaded: bool,
) -> Vec<u32> {
    let (depth, stencil) = match framebuffer {
        Some(_) => (glow::DEPTH_ATTACHMENT, glow::STENCIL_ATTACHMENT),
        None => (glow::DEPTH, glow::STENCIL),
    };
    let discards = |loads: bool, store: StoreOp| store == StoreOp::Discard && !(keeps_loaded && loads);
    let depth = discards(matches!(attachment.depth, LoadOp::Load), attachment.depth_store).then_some(depth);
    let stencil = (has_stencil && discards(matches!(attachment.stencil, LoadOp::Load), attachment.stencil_store))
        .then_some(stencil);
    depth.into_iter().chain(stencil).collect()
}

/// Sets, on `gl`'s context of the state `state`, the state of a draw in
/// `open` with `pipeline`, which is another than the last draw's where
/// `changed`, and `dynamic`, where it differs from the last draw's. Leaves
/// alone the attachments that the pass doesn't name. Lines are drawn at
/// widths in `line_widths`.
pub(super) fn set_state(
    (gl, state): (&Gl, &mut State),
    open: &OpenPass,
    pipeline: &Pipeline,
    changed: bool,
    dynamic: &DynamicState,
    line_widths: &RangeInclusive<f32>,
) {
    let (color, depth_stencil) = open.attachments;
    let changes = open.state.diff_dynamic(*dynamic, changed);
    let fixed = &pipeline.state;
    // An imported framebuffer keeps the attachment that a pass leaves
    // out bound, which the draw leaves alone.
    if let Some(range) = changes.depth_range {
        let depth = if depth_stencil { fixed.depth } else { DepthState::from(&DepthMode::disabled()) };
        let mask = if depth.write { DepthMaskType::ReadWrite } else { DepthMaskType::ReadOnly };
        state.set_depth_mode(gl, &DepthMode { func: depth.compare, mask, range });
    }
    if let Some(reference) = changes.stencil_reference {
        let stencil = if depth_stencil { fixed.stencil } else { StencilState::from(&StencilMode::disabled()) };
        state.set_stencil_mode(
            gl,
            &StencilMode {
                test: stencil.test,
                ref_: reference,
                mask: stencil.write_mask,
                fail: stencil.fail,
                depth_fail: stencil.depth_fail,
                pass: stencil.pass,
            },
        );
    }
    if let Some(blend_color) = changes.blend_constant {
        let mask = if color { fixed.color_mask } else { ColorMode::disabled().mask };
        let color_mode = ColorMode { blend_function: fixed.blend, blend_color, mask };
        state.set_color_mode(gl, &color_mode);
    }
    if let Some(width) = changes.line_width {
        state.set_line_width(gl, width.clamp(*line_widths.start(), *line_widths.end()));
    }
    if let Some(scissor) = changes.scissor {
        // A rectangle counted from the top, from the bottom as GL counts it.
        let height = open.state.target.size.height as i32;
        let rect = (
            scissor.x as i32,
            height - scissor.y as i32 - scissor.height as i32,
            scissor.width as i32,
            scissor.height as i32,
        );
        state.set_scissor(gl, Some(rect));
    }
    if changed {
        state.set_cull_face_mode(gl, fixed.cull);
        state.use_program(gl, Some(pipeline.program));
    }
}

/// The vertex attributes of `geometry` that `program` reads, from `bases`,
/// its base vertex and first instance.
pub(super) fn attribute_pointers(
    geometry: &Geometry,
    program: &Program,
    DrawOffsets { base_vertex, first_instance }: DrawOffsets,
) -> Result<Vec<AttributePointer>, GpuError> {
    let mut pointers = Vec::new();
    for (&(_, object, offset), layout) in geometry.vertex_buffers.iter().zip(&geometry.layouts) {
        let (first, divisor) = match layout.step {
            VertexStep::Vertex => (i64::from(base_vertex), 0),
            VertexStep::Instance => (i64::from(first_instance), 1),
        };
        for attribute in &layout.attributes {
            // The program reads no such attribute, or optimized it out.
            let Some(location) = program.location(layout.step, attribute.location) else {
                continue;
            };
            let format = enums::attribute_format(attribute.format);
            let start = offset as i64 + i64::from(attribute.offset) + i64::from(layout.stride) * first;
            let start = i32::try_from(start)
                .map_err(|_| GpuError::invalid(format!("vertex attribute {} at offset {start}", attribute.location)))?;
            pointers.push(AttributePointer {
                location,
                buffer: object,
                format,
                stride: layout.stride as i32,
                offset: start,
                divisor,
            });
        }
    }
    Ok(pointers)
}

/// Deletes `buffer`, with the context current.
pub(super) fn delete_buffer(gl: &Gl, state: &mut State, buffer: BufferID) {
    #[cfg(not(target_family = "wasm"))]
    state.forget_uniform_buffer(buffer);
    #[cfg(target_family = "wasm")]
    let _ = state;
    // SAFETY: the buffer is alive, and only the backend's.
    unsafe { gl.delete_buffer(buffer) };
}

/// Deletes `program`, with the context current.
pub(super) fn delete_program(gl: &Gl, state: &mut State, program: ProgramID) {
    state.forget_program(program);
    // SAFETY: the program is alive, and only the backend's.
    unsafe { gl.delete_program(program) };
}

/// Deletes the vertex arrays of `geometry`, with the context current.
pub(super) fn delete_vertex_arrays(gl: &Gl, state: &mut State, geometry: &Geometry) {
    for &(_, vertex_array) in &geometry.vertex_arrays {
        state.forget_vertex_array(vertex_array);
        // SAFETY: the vertex array is alive, and only the geometry's.
        unsafe { gl.delete_vertex_array(vertex_array) };
    }
}

/// The error of a shader that failed to compile or link, as `message` says:
/// [`GpuError::out_of_memory`] where GL recorded that it ran out of memory.
pub(super) fn build_error(gl: &Gl, message: String) -> GpuError {
    if take_errors(gl).any(|error| error == glow::OUT_OF_MEMORY) {
        GpuError::out_of_memory(message)
    } else {
        GpuError::invalid(message)
    }
}

/// Takes the errors GL recorded, which waits for GL to run every call so far.
/// GL keeps one flag per kind of error, so there are only a few; a lost
/// context can report one on every call, so this stops after a handful.
pub(super) fn take_errors(gl: &Gl) -> impl Iterator<Item = u32> + '_ {
    // SAFETY: no preconditions.
    core::iter::from_fn(|| Some(unsafe { gl.get_error() }).filter(|&error| error != glow::NO_ERROR)).take(8)
}

/// Reads `region` of the bound framebuffer, `height` pixels tall, as RGBA
/// texels in rows from the top: GL's rows start at the bottom.
pub(crate) fn read_pixels(
    (gl, state, bytes): (&Gl, &mut State, Bytes<'_>),
    height: u32,
    region: TextureRegion,
) -> Vec<u8> {
    let row = region.size.width as usize * 4;
    let mut pixels = vec![0u8; row * region.size.height as usize];
    if pixels.is_empty() {
        return pixels;
    }
    // Packed tightly into `pixels`.
    state.set_pixel_store_pack_alignment(gl, 1);
    let bottom = height - region.y - region.size.height;
    let rect = [region.x as i32, bottom as i32, region.size.width as i32, region.size.height as i32];
    // SAFETY: `pixels` holds the region's RGBA texels.
    unsafe { bytes.read_pixels(rect, &mut pixels) };
    // GL's rows start at the bottom: copied out from the last, whole rows
    // at a time.
    let mut flipped = Vec::with_capacity(pixels.len());
    for texels in pixels.chunks_exact(row).rev() {
        flipped.extend_from_slice(texels);
    }
    flipped
}

#[cfg(test)]
mod tests {
    use mln_gfx::gpu::{DepthStencilAttachment, LoadOp, StoreOp, TextureId};

    use super::discarded_attachments;

    /// The depth and stencil of the default framebuffer that a pass with
    /// `depth_stencil` discards, keeping what it loads where `keeps_loaded`.
    fn discarded(depth_stencil: DepthStencilAttachment, keeps_loaded: bool) -> Vec<u32> {
        discarded_attachments(None, depth_stencil, true, keeps_loaded)
    }

    #[test]
    fn a_pass_that_keeps_what_it_loads_discards_only_what_it_clears() {
        let cleared = DepthStencilAttachment::cleared(TextureId::default(), StoreOp::Discard);
        let loaded = DepthStencilAttachment { depth: LoadOp::Load, stencil: LoadOp::Load, ..cleared };
        let loads_depth = DepthStencilAttachment { stencil: LoadOp::Clear(0), ..loaded };
        assert_eq!(discarded(cleared, true), [glow::DEPTH, glow::STENCIL]);
        assert_eq!(discarded(loaded, true), Vec::<u32>::new());
        assert_eq!(discarded(loads_depth, true), [glow::STENCIL]);
        assert_eq!(discarded(loaded, false), [glow::DEPTH, glow::STENCIL]);
    }
}
