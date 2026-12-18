#![expect(unsafe_code, reason = "browser Wasm is single-threaded")]

use std::sync::Arc;

use mln_engine::image::{GpuImage, WeakGpuImage};
use mln_gfx::Size;
use mln_gl::{GlImage, RendererBackend, WebTexture};
use web_sys::{
    WebGl2RenderingContext as Gl, WebGlFramebuffer, WebGlProgram, WebGlTexture, WebGlUniformLocation,
    WebGlVertexArrayObject,
};

use super::{SHEET_HEIGHT, SHEET_WIDTH};

const VERT: &str = "#version 300 es
void main() {
    float x = float((gl_VertexID << 1) & 2) * 2.0 - 1.0;
    float y = float(gl_VertexID & 2) * 2.0 - 1.0;
    gl_Position = vec4(x, y, 0.0, 1.0);
}
";

const FRAG: &str = include_str!(concat!(env!("OUT_DIR"), "/forecast_sheet_es300.frag"));

struct OwnedTexture {
    gl: Gl,
    texture: WebGlTexture,
}

// SAFETY: `wasm32-unknown-unknown` runs on one browser thread.
unsafe impl Send for OwnedTexture {}
// SAFETY: `wasm32-unknown-unknown` runs on one browser thread.
unsafe impl Sync for OwnedTexture {}

impl Drop for OwnedTexture {
    fn drop(&mut self) {
        self.gl.delete_texture(Some(&self.texture));
    }
}

struct Slot {
    owned: Arc<OwnedTexture>,
    frame: WeakGpuImage,
}

pub(super) struct Painter {
    gl: Gl,
    program: WebGlProgram,
    time_loc: Option<WebGlUniformLocation>,
    vao: WebGlVertexArrayObject,
    fbo: WebGlFramebuffer,
    slots: Vec<Slot>,
}

// SAFETY: `wasm32-unknown-unknown` runs on one browser thread.
unsafe impl Send for Painter {}

impl Painter {
    pub(super) fn new(backend: &RendererBackend) -> Option<Self> {
        backend.with_webgl2(|gl| {
            let vs = compile_shader(gl, Gl::VERTEX_SHADER, VERT)?;
            let fs = compile_shader(gl, Gl::FRAGMENT_SHADER, FRAG)?;
            let program = gl.create_program()?;
            gl.attach_shader(&program, &vs);
            gl.attach_shader(&program, &fs);
            gl.link_program(&program);
            gl.delete_shader(Some(&vs));
            gl.delete_shader(Some(&fs));
            if !gl.get_program_parameter(&program, Gl::LINK_STATUS).as_bool().unwrap_or(false) {
                let log = gl.get_program_info_log(&program).unwrap_or_default();
                tracing::warn!(target: "mln_example::lab", %log, "Cannot link WebGL2 forecast shader");
                gl.delete_program(Some(&program));
                return None;
            }
            let time_loc = gl.get_uniform_location(&program, "_immediates_binding_fs");
            let vao = gl.create_vertex_array()?;
            let fbo = gl.create_framebuffer()?;
            Some(Self { gl: gl.clone(), program, time_loc, vao, fbo, slots: Vec::new() })
        })
    }

    pub(super) fn matches(&self, backend: &RendererBackend) -> bool {
        backend.with_webgl2(|gl| gl == &self.gl)
    }

    pub(super) fn render(&mut self, backend: &RendererBackend, seconds: f32) -> Option<GpuImage> {
        let idx = if let Some(i) = self.slots.iter().position(|slot| !slot.frame.is_live()) {
            i
        } else {
            let texture = backend.with_webgl2(|gl| {
                let tex = gl.create_texture()?;
                gl.bind_texture(Gl::TEXTURE_2D, Some(&tex));
                gl.tex_storage_2d(Gl::TEXTURE_2D, 1, Gl::RGBA8, SHEET_WIDTH as i32, SHEET_HEIGHT as i32);
                gl.tex_parameteri(Gl::TEXTURE_2D, Gl::TEXTURE_MIN_FILTER, Gl::LINEAR as i32);
                gl.tex_parameteri(Gl::TEXTURE_2D, Gl::TEXTURE_MAG_FILTER, Gl::LINEAR as i32);
                gl.bind_texture(Gl::TEXTURE_2D, None);
                Some(tex)
            })?;
            self.slots.push(Slot {
                owned: Arc::new(OwnedTexture { gl: self.gl.clone(), texture }),
                frame: WeakGpuImage::default(),
            });
            self.slots.len() - 1
        };
        let slot = &mut self.slots[idx];

        backend.with_webgl2(|gl| {
            gl.bind_framebuffer(Gl::FRAMEBUFFER, Some(&self.fbo));
            gl.framebuffer_texture_2d(
                Gl::FRAMEBUFFER,
                Gl::COLOR_ATTACHMENT0,
                Gl::TEXTURE_2D,
                Some(&slot.owned.texture),
                0,
            );
            gl.viewport(0, 0, SHEET_WIDTH as i32, SHEET_HEIGHT as i32);
            gl.disable(Gl::SCISSOR_TEST);
            gl.disable(Gl::DEPTH_TEST);
            gl.disable(Gl::STENCIL_TEST);
            gl.disable(Gl::BLEND);
            gl.disable(Gl::CULL_FACE);
            gl.color_mask(true, true, true, true);
            gl.clear_color(0.0, 0.0, 0.0, 0.0);
            gl.clear(Gl::COLOR_BUFFER_BIT);
            gl.use_program(Some(&self.program));
            gl.uniform4f(self.time_loc.as_ref(), seconds, 0.0, 0.0, 0.0);
            gl.bind_vertex_array(Some(&self.vao));
            gl.draw_arrays(Gl::TRIANGLES, 0, 3);
            gl.bind_vertex_array(None);
            gl.framebuffer_texture_2d(Gl::FRAMEBUFFER, Gl::COLOR_ATTACHMENT0, Gl::TEXTURE_2D, None, 0);
            gl.bind_framebuffer(Gl::FRAMEBUFFER, None);
        });

        let owner: Arc<dyn std::any::Any + Send + Sync> = Arc::<OwnedTexture>::clone(&slot.owned);
        let image = GlImage::new(WebTexture::new(slot.owned.texture.clone()), Size::new(SHEET_WIDTH, SHEET_HEIGHT))
            .with_owner(owner);
        let handle = GpuImage::new(image);
        slot.frame = handle.downgrade();
        Some(handle)
    }
}

impl Drop for Painter {
    fn drop(&mut self) {
        self.gl.delete_framebuffer(Some(&self.fbo));
        self.gl.delete_vertex_array(Some(&self.vao));
        self.gl.delete_program(Some(&self.program));
    }
}

fn compile_shader(gl: &Gl, kind: u32, source: &str) -> Option<web_sys::WebGlShader> {
    let shader = gl.create_shader(kind)?;
    gl.shader_source(&shader, source);
    gl.compile_shader(&shader);
    if !gl.get_shader_parameter(&shader, Gl::COMPILE_STATUS).as_bool().unwrap_or(false) {
        let log = gl.get_shader_info_log(&shader).unwrap_or_default();
        tracing::warn!(target: "mln_example::lab", %log, "Cannot compile WebGL2 forecast shader");
        gl.delete_shader(Some(&shader));
        return None;
    }
    Some(shader)
}
