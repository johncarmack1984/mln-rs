#![expect(unsafe_code, reason = "OpenGL shader compilation and offscreen rendering via glow")]

use mln_engine::image::GpuImage;
use mln_gfx::Size;
use mln_gl::glow::{self, HasContext as _};
use mln_gl::{Device, GlImage, SharedContext};

use super::{SHEET_HEIGHT, SHEET_WIDTH};

const FRAG_ES300: &str = include_str!(concat!(env!("OUT_DIR"), "/forecast_sheet_es300.frag"));
const FRAG_GL330: &str = include_str!(concat!(env!("OUT_DIR"), "/forecast_sheet_gl330.frag"));

pub(super) struct Painter {
    device: Device,
    device_addr: usize,
    context: SharedContext,
    program: glow::NativeProgram,
    time_loc: Option<glow::NativeUniformLocation>,
    vao: glow::NativeVertexArray,
    fbo: glow::NativeFramebuffer,
}

impl Painter {
    pub(super) fn new(device: &Device) -> Option<Self> {
        let mut context = SharedContext::new(device).ok()?;
        let built = context.with_gl(|gl| {
            let embedded = gl.version().is_embedded;
            let header = if embedded { "#version 300 es\n" } else { "#version 330 core\n" };
            let vert_src = format!(
                "{header}void main() {{ float x = float((gl_VertexID << 1) & 2) * 2.0 - 1.0; float y = float(gl_VertexID & 2) * 2.0 - 1.0; gl_Position = vec4(x, y, 0.0, 1.0); }}\n"
            );
            let frag_src = if embedded { FRAG_ES300 } else { FRAG_GL330 };
            // SAFETY: context is current.
            unsafe {
                let vs = compile_shader(gl, glow::VERTEX_SHADER, &vert_src)?;
                let fs = compile_shader(gl, glow::FRAGMENT_SHADER, frag_src)?;
                let program = gl.create_program().ok()?;
                gl.attach_shader(program, vs);
                gl.attach_shader(program, fs);
                gl.link_program(program);
                gl.delete_shader(vs);
                gl.delete_shader(fs);
                if !gl.get_program_link_status(program) {
                    let log = gl.get_program_info_log(program);
                    tracing::warn!(target: "mln_example::lab", %log, "Cannot link GL forecast shader");
                    gl.delete_program(program);
                    return None;
                }
                let time_loc = gl.get_uniform_location(program, "_immediates_binding_fs");
                let vao = gl.create_vertex_array().ok()?;
                let fbo = gl.create_framebuffer().ok()?;
                Some((program, time_loc, vao, fbo))
            }
        })?;
        let (program, time_loc, vao, fbo) = built;
        Some(Self {
            device: device.clone(),
            device_addr: std::ptr::from_ref(device) as usize,
            context,
            program,
            time_loc,
            vao,
            fbo,
        })
    }

    pub(super) fn matches(&self, device: &Device) -> bool {
        self.device_addr == std::ptr::from_ref(device) as usize
    }

    pub(super) fn render(&mut self, seconds: f32) -> Option<GpuImage> {
        let texture = self.context.with_gl(|gl| unsafe {
            let tex = gl.create_texture().ok()?;
            gl.bind_texture(glow::TEXTURE_2D, Some(tex));
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA8 as i32,
                SHEET_WIDTH as i32,
                SHEET_HEIGHT as i32,
                0,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(None),
            );
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAX_LEVEL, 0);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::LINEAR as i32);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, glow::LINEAR as i32);
            gl.bind_texture(glow::TEXTURE_2D, None);

            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.fbo));
            gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, Some(tex), 0);
            gl.viewport(0, 0, SHEET_WIDTH as i32, SHEET_HEIGHT as i32);
            gl.disable(glow::SCISSOR_TEST);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::STENCIL_TEST);
            gl.disable(glow::BLEND);
            gl.disable(glow::CULL_FACE);
            gl.color_mask(true, true, true, true);
            gl.use_program(Some(self.program));
            gl.uniform_4_f32(self.time_loc.as_ref(), seconds, 0.0, 0.0, 0.0);
            gl.bind_vertex_array(Some(self.vao));
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
            gl.bind_vertex_array(None);
            gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, None, 0);
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            // Ensure texture writes are visible across share-group contexts.
            gl.finish();
            Some(tex)
        })?;

        // SAFETY: `texture` is a fresh, complete RGBA8 2D texture in `self.device`'s
        // share group, finished above, and transferred to `self.device` for deletion.
        let image = unsafe { GlImage::owned(&self.device, texture.0, Size::new(SHEET_WIDTH, SHEET_HEIGHT)) };
        Some(GpuImage::new(image))
    }
}

impl Drop for Painter {
    fn drop(&mut self) {
        self.context.with_gl(|gl| unsafe {
            gl.delete_framebuffer(self.fbo);
            gl.delete_vertex_array(self.vao);
            gl.delete_program(self.program);
        });
    }
}

unsafe fn compile_shader(gl: &glow::Context, kind: u32, source: &str) -> Option<glow::NativeShader> {
    // SAFETY: caller holds current GL context.
    unsafe {
        let shader = gl.create_shader(kind).ok()?;
        gl.shader_source(shader, source);
        gl.compile_shader(shader);
        if !gl.get_shader_compile_status(shader) {
            let log = gl.get_shader_info_log(shader);
            tracing::warn!(target: "mln_example::lab", %log, "Cannot compile GL forecast shader");
            gl.delete_shader(shader);
            return None;
        }
        Some(shader)
    }
}
