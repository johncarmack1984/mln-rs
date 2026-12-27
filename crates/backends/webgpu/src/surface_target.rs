//! Frames presented to a browser `HTMLCanvasElement` or `OffscreenCanvas`
//! through its `"webgpu"` `GPUCanvasContext`.

use mln_gfx::frame::{FrameImage, FrameTarget, Handoff};
use mln_gfx::gpu::{
    Gpu as _, ReadbackId, ResourceId, TargetFormats, TextureDesc, TextureFormat, TextureId, TextureRegion,
    TextureUsage, Wait, destroy_unused,
};
use mln_gfx::{Error, FramePixels, Size};
use wasm_bindgen::JsValue;

use super::device::{Device, RendererBackend, SurfaceFormat};
use super::gpu::WebGpu;
use super::js::{self, texture_usage};
use crate::log_target;

/// What an overlay draws into ([`SurfaceTarget::set_overlay`]): the frame's
/// surface texture view, after the map and before it is presented.
pub struct OverlayTarget<'a> {
    pub device: &'a JsValue,
    pub queue: &'a JsValue,
    pub view: &'a JsValue,
    pub format: SurfaceFormat,
    /// In physical pixels.
    pub size: Size,
}

/// Draws over a frame ([`SurfaceTarget::set_overlay`]), submitting its own
/// commands to the queue.
pub type Overlay = Box<dyn FnMut(&OverlayTarget<'_>)>;

/// How a [`SurfaceTarget`] configures its canvas context.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceOptions {
    /// Ignored in the browser (the compositor paces presentation).
    pub cap_frame_rate: bool,
    /// The canvas texture format, or `None` for the browser's preferred canvas
    /// format (`navigator.gpu.getPreferredCanvasFormat()`).
    pub format: Option<SurfaceFormat>,
}

impl Default for SurfaceOptions {
    fn default() -> Self {
        Self { cap_frame_rate: true, format: None }
    }
}

/// Frames presented to a browser WebGPU canvas context.
pub struct SurfaceTarget {
    state: Box<State>,
}

struct State {
    ctx: u32,
    /// The canvas texture imported for this frame.
    current: Option<(TextureId, Size)>,
    /// Depth-stencil texture handle and physical size.
    depth_stencil: Option<(TextureId, Size)>,
    overlay: Option<Overlay>,

    format: SurfaceFormat,
    usage: u32,
    depth_stencil_format: TextureFormat,
    size: Size,
    configured: Option<Size>,

    readback_requested: bool,
    pending_readback: Option<(ReadbackId, Size)>,
    readback: Option<FramePixels>,
    device: Device,
}

impl SurfaceTarget {
    /// A target on `backend` presenting to `canvas` (`HTMLCanvasElement` or
    /// `OffscreenCanvas`) at `framebuffer_size` physical pixels.
    pub fn from_canvas(
        backend: &RendererBackend,
        canvas: &JsValue,
        framebuffer_size: Size,
        options: SurfaceOptions,
    ) -> Result<SurfaceTarget, Error> {
        let ctx =
            js::get_canvas_context(canvas).map_err(|e| Error::failed(format!("creating a canvas context: {e:?}")))?;
        if ctx == 0 {
            return Err(Error::unsupported("the canvas has no WebGPU context"));
        }
        let device = backend.device();
        let format = options.format.unwrap_or_else(|| SurfaceFormat::from_code(js::preferred_canvas_format()));
        let depth_stencil_format = if device.limits().has_depth32float_stencil8 {
            TextureFormat::Depth32FloatStencil8
        } else {
            TextureFormat::Depth24PlusStencil8
        };
        let usage = texture_usage::RENDER_ATTACHMENT | texture_usage::COPY_SRC;

        Ok(SurfaceTarget {
            state: Box::new(State {
                ctx,
                current: None,
                depth_stencil: None,
                overlay: None,
                format,
                usage,
                depth_stencil_format,
                size: framebuffer_size,
                configured: None,
                readback_requested: false,
                pending_readback: None,
                readback: None,
                device: device.clone(),
            }),
        })
    }

    /// The format the surface is configured with.
    #[must_use]
    pub fn format(&self) -> SurfaceFormat {
        self.state.format
    }

    /// The size of the frames, in physical pixels.
    #[must_use]
    pub fn size(&self) -> Size {
        self.state.size
    }

    /// Copies the next presented frame, for [`take_readback`](Self::take_readback).
    pub fn request_readback(&mut self) {
        self.state.readback_requested = true;
    }

    /// The frame copied after [`request_readback`](Self::request_readback),
    /// once it is mapped on a later turn of the event loop.
    #[must_use]
    pub fn take_readback(&mut self, gpu: &mut WebGpu) -> Option<FramePixels> {
        self.state.finish_readback(gpu);
        self.state.readback.take()
    }

    /// Draws `overlay` over each frame from now on, after the map and before
    /// the frame is presented and read back, or stops with `None`.
    pub fn set_overlay(&mut self, overlay: Option<Overlay>) {
        self.state.overlay = overlay;
    }
}

impl State {
    fn acquire(&mut self, gpu: &mut WebGpu) -> Option<(TextureId, Size)> {
        if self.current.is_some() {
            return self.current;
        }
        let max = self.device.limits().max_texture_dimension_2d;
        let size = mln_gfx::webgpu::clamp_size_to_limit(self.size, max);
        if size.width == 0 || size.height == 0 {
            return None;
        }
        if self.configured != Some(size) {
            if let Err(error) = js::configure_context(
                self.ctx,
                self.device.id(),
                self.format.code(),
                self.usage,
                size.width,
                size.height,
            ) {
                tracing::error!(target: log_target::RENDER, ?error, "Configuring the WebGPU canvas failed");
                return None;
            }
            self.configured = Some(size);
        }
        let mut dims = [0u32; 2];
        let tex = js::current_texture(self.ctx, &mut dims);
        if tex == 0 {
            self.configured = None;
            return None;
        }
        let actual = Size::new(dims[0], dims[1]);
        if actual.width == 0 || actual.height == 0 {
            js::free(tex);
            return None;
        }
        let color = gpu.import_texture_handle(
            tex,
            actual,
            Some(self.format.to_texture_format()),
            TextureUsage { sampled: false, render_target: true, copy_src: true, transient: false },
        );
        self.current = Some((color, actual));
        self.current
    }

    fn depth_stencil(&mut self, gpu: &mut WebGpu, size: Size) -> Option<TextureId> {
        if let Some((id, old_size)) = self.depth_stencil {
            if size == old_size {
                return Some(id);
            }
            destroy_unused(gpu, [ResourceId::Texture(id)]);
            self.depth_stencil = None;
        }
        let id = gpu
            .create_texture(&TextureDesc {
                label: "canvas depth and stencil",
                size,
                format: self.depth_stencil_format,
                usage: TextureUsage { sampled: false, render_target: true, copy_src: false, transient: false },
                mipmapped: false,
                sample_count: 1,
            })
            .map_err(|error| tracing::error!(target: log_target::RENDER, %error, "Creating a depth texture failed"))
            .ok()?;
        self.depth_stencil = Some((id, size));
        Some(id)
    }

    fn read_back(&mut self, gpu: &mut WebGpu, color: TextureId, size: Size) {
        let readback = gpu.read_texture(color, TextureRegion::whole(size));
        match readback {
            Ok(readback) => {
                if let Some((stale, _)) = self.pending_readback.replace((readback, size)) {
                    destroy_unused(gpu, [ResourceId::Readback(stale)]);
                }
            }
            Err(error) => log_readback_failed(&error),
        }
    }

    fn finish_readback(&mut self, gpu: &mut WebGpu) {
        let Some((readback, size)) = self.pending_readback.take() else {
            return;
        };
        let mut texels = match gpu.take_readback(readback, Wait::No) {
            Ok(Some(texels)) => texels,
            Ok(None) => {
                self.pending_readback = Some((readback, size));
                return;
            }
            Err(error) => {
                log_readback_failed(&error);
                return;
            }
        };
        if self.format == SurfaceFormat::Bgra8Unorm {
            for texel in texels.as_chunks_mut::<4>().0 {
                texel.swap(0, 2);
            }
        }
        self.readback = Some(FramePixels { size, data: texels });
    }

    fn begin_frame(&mut self, gpu: &mut WebGpu) -> Option<FrameImage> {
        let (color, size) = self.acquire(gpu)?;
        let Some(depth_stencil) = self.depth_stencil(gpu, size) else {
            if let Some((stale, _)) = self.current.take() {
                destroy_unused(gpu, [ResourceId::Texture(stale)]);
            }
            return None;
        };
        let color_format = self.format.to_texture_format();
        let targets = TargetFormats::single(Some(color_format), Some(self.depth_stencil_format));
        Some(FrameImage {
            size,
            color,
            depth_stencil: Some(depth_stencil),
            keeps_depth: false,
            depth_attachable_to_any_color: true,
            targets,
        })
    }

    fn end_frame(&mut self, gpu: &mut WebGpu) -> Result<Handoff, Error> {
        let Some((color, size)) = self.current.take() else {
            return Ok(Handoff::Dropped);
        };
        if let Err(error) = gpu.flush(Wait::No) {
            destroy_unused(gpu, [ResourceId::Texture(color)]);
            return Err(Error::failed(format!("submitting a canvas frame: {error}")));
        }
        if let Some(overlay) = self.overlay.as_mut()
            && let Some(view) = gpu.texture_view(color)
        {
            let device = self.device.device();
            let queue = js::get_handle(self.device.queue_id());
            overlay(&OverlayTarget { device: &device, queue: &queue, view: &view, format: self.format, size });
        }
        if std::mem::take(&mut self.readback_requested) {
            self.read_back(gpu, color, size);
        }
        destroy_unused(gpu, [ResourceId::Texture(color)]);
        Ok(Handoff::Presented)
    }
}

impl FrameTarget for SurfaceTarget {
    type Gpu = WebGpu;

    fn resize(&mut self, _gpu: &mut WebGpu, size: Size) {
        self.state.size = size;
    }

    fn begin_frame(&mut self, gpu: &mut WebGpu) -> Option<FrameImage> {
        self.state.begin_frame(gpu)
    }

    fn end_frame(&mut self, gpu: &mut WebGpu) -> Result<Handoff, Error> {
        self.state.end_frame(gpu)
    }

    fn tear_down(&mut self, gpu: &mut WebGpu) {
        let state = &mut *self.state;
        if let Some((readback, _)) = state.pending_readback.take() {
            destroy_unused(gpu, [ResourceId::Readback(readback)]);
        }
        for (id, _) in [state.current.take(), state.depth_stencil.take()].into_iter().flatten() {
            destroy_unused(gpu, [ResourceId::Texture(id)]);
        }
    }
}

fn log_readback_failed(error: &mln_gfx::gpu::GpuError) {
    tracing::error!(target: log_target::RENDER, %error, "Reading a WebGPU frame failed");
}

impl Drop for State {
    fn drop(&mut self) {
        js::unconfigure_context(self.ctx);
    }
}
