// A ring of images that the target allocates and renders into for the host to
// import elsewhere: dmabufs on Linux and FreeBSD (dma_buf.rs), Android
// hardware buffers on Android (hardware_buffer.rs), and DXGI shared textures
// on Windows (dxgi.rs).
//
// GL renders into memory that it imports rather than exports: the target
// allocates each buffer, imports it into GL (through EGL_KHR_image_base +
// GL_OES_EGL_image on EGL, or WGL_NV_DX_interop2 on WGL), renders frames into
// a generation's canvas texture, and blits upside down into the slot's buffer
// at frame end: GL's rows start at the bottom of the image, and readers of a
// dmabuf, hardware buffer, or DXGI texture take its first row as the top. The
// ring target (mln_gfx::ring) keeps the generations that a resize leaves to
// the frames the host holds.

#[cfg(not(target_os = "android"))]
use std::convert::Infallible;
use std::sync::Arc;

use glow::HasContext;
use mln_gfx::gpu::{GpuError, TargetFormats, TextureDesc, TextureId, TextureUsage};
use mln_gfx::ring::{self, RingBackend, RingTextures};
use mln_gfx::{
    ConsumerSync, Error, ExportKind, ExportKinds, ExportedFrame, ExportedImage, ExportedRing, FrameDepth, GpuSync,
    NativeTexture, Size, SyncKind, SyncKinds, SyncPlan,
};

use crate::borrowed_target::leave_host_depth;
use crate::device::Device;
use crate::frame_image::{COLOR, DEPTH_STENCIL};
use crate::gpu::GlGpu;
#[cfg(target_os = "android")]
use crate::log_target;
use crate::renderer_backend::RendererBackend;
use crate::state::State;
use crate::types::{FramebufferID, Gl, TextureID};

#[cfg(all(not(windows), not(target_os = "android")))]
mod dma_buf;
#[cfg(windows)]
mod dxgi;
#[cfg(target_os = "android")]
mod hardware_buffer;

pub(crate) use backend::Exporter;
#[cfg(windows)]
use dxgi as backend;
#[cfg(not(windows))]
use egl_backend as backend;
#[cfg(not(windows))]
use egl_backend::Images;

/// Platform-specific buffer allocation and GL import contract shared by EGL
/// (dmabuf / Android hardware buffer) and WGL (DXGI shared texture).
trait PlatformExporter: Sized {
    type Layout;
    type Memory: PlatformMemory<Self::Layout>;
    type Generation: PlatformGeneration<Self::Layout, Self::Memory>;

    const KIND: ExportKind;
    const EXPOSES_GL_TEXTURE: bool;

    fn layout(&self, ring: &ExportedRing) -> Result<Self::Layout, Error>;
    fn sync_kinds(&self) -> SyncPlan;
    fn begin_generation(self: &Arc<Self>) -> Result<Self::Generation, Error>;
}

trait PlatformMemory<Layout> {
    fn exported(&self, layout: &Layout) -> ExportedImage;
}

trait PlatformGeneration<Layout, Memory> {
    type Slot: Copy;
    type Blit: PlatformBlit;

    fn create_slot(
        &mut self,
        gl: &Gl,
        state: &mut State,
        layout: &Layout,
        size: Size,
    ) -> Result<(Memory, Self::Slot, TextureID), Error>;

    fn lock_slot(&self, _slot: Self::Slot) -> bool {
        true
    }

    fn unlock_slot(&self, _slot: Self::Slot) -> bool {
        true
    }

    fn delete_slot(&mut self, gl: &Gl, state: &mut State, slot: Self::Slot, texture: TextureID);

    fn drop_slot_without_context(&self, _slot: Self::Slot) {}

    fn close(&mut self) {}

    fn blit_backend(&self) -> Self::Blit;

    fn blit_slot(slot: Self::Slot) -> <Self::Blit as PlatformBlit>::Slot;
}

trait PlatformBlit {
    type Slot: Copy;
    const NEEDS_UNBIND: bool = false;

    fn lock(&self, _slot: Self::Slot) -> bool {
        true
    }

    fn unlock(&self, _slot: Self::Slot) -> bool {
        true
    }
}

type Layout = <Exporter as PlatformExporter>::Layout;
type Memory = <Exporter as PlatformExporter>::Memory;
type Generation = <Exporter as PlatformExporter>::Generation;
type SlotBackend = <Generation as PlatformGeneration<Layout, Memory>>::Slot;
type BlitBackend = <Generation as PlatformGeneration<Layout, Memory>>::Blit;
type BlitSlot = <BlitBackend as PlatformBlit>::Slot;

#[cfg(not(windows))]
mod egl_backend {
    use std::ffi::c_void;
    use std::sync::Arc;

    use glow::HasContext;
    use khronos_egl as egl;
    use mln_gfx::{Error, ExportKind, ExportedImage, ExportedRing, Size, SyncKind, SyncKinds, SyncPlan};

    #[cfg(not(target_os = "android"))]
    use super::dma_buf as platform;
    #[cfg(target_os = "android")]
    use super::hardware_buffer as platform;
    use super::{PlatformBlit, PlatformExporter, PlatformGeneration, PlatformMemory, delete_texture};
    use crate::device::Device;
    use crate::log_target;
    use crate::state::State;
    use crate::types::{Gl, TextureID};

    type CreateImage =
        unsafe extern "system" fn(*mut c_void, *mut c_void, egl::Enum, *mut c_void, *const egl::Int) -> *mut c_void;
    type DestroyImage = unsafe extern "system" fn(*mut c_void, *mut c_void) -> egl::Boolean;
    type ImageTargetTexture = unsafe extern "system" fn(u32, *mut c_void);

    /// The display's `EGLImage`s (`EGL_KHR_image_base`), and the GL function
    /// that makes a texture of one (`GL_OES_EGL_image`).
    #[cfg_attr(test, derive(Clone, Copy))]
    pub(super) struct Images {
        display: *mut c_void,
        create_image: CreateImage,
        destroy_image: DestroyImage,
        image_target_texture: ImageTargetTexture,
    }

    impl Images {
        /// An image of `buffer`, of the kind `target`, without a context.
        ///
        /// # Safety
        ///
        /// `buffer` and `attributes`, which end with `EGL_NONE`, are valid for
        /// `target`.
        pub(super) unsafe fn create(
            &self,
            target: egl::Enum,
            buffer: *mut c_void,
            attributes: &[egl::Int],
        ) -> Option<*mut c_void> {
            // SAFETY: the caller's contract.
            let image =
                unsafe { (self.create_image)(self.display, std::ptr::null_mut(), target, buffer, attributes.as_ptr()) };
            (!image.is_null()).then_some(image)
        }

        /// Destroys `image`, which nothing uses but the textures over it, which
        /// keep its storage.
        fn destroy(&self, image: *mut c_void) {
            // SAFETY: the image is the display's, and the caller's.
            unsafe { (self.destroy_image)(self.display, image) };
        }
    }

    impl PlatformMemory<platform::Layout> for platform::Memory {
        fn exported(&self, layout: &platform::Layout) -> ExportedImage {
            platform::Memory::exported(self, layout)
        }
    }

    /// What renders into a display's shared images: the EGL and GL functions
    /// that import them, what allocates them, and on Android the sync files
    /// that hand them over.
    pub(crate) struct Exporter {
        images: Images,
        source: platform::Source,
        #[cfg(target_os = "android")]
        fences: Option<super::hardware_buffer::Fences>,
    }

    // SAFETY: the display, the source's allocator and the functions may be used
    // from any thread; the target calls the GL function only with its context
    // current.
    unsafe impl Send for Exporter {}
    // SAFETY: as above.
    unsafe impl Sync for Exporter {}

    impl Exporter {
        /// The exporter of `device`'s display, once an image of it imports, or
        /// `None` where the display or the system can't.
        pub(crate) fn probe(device: &Device) -> Option<Exporter> {
            let exporter = Self::load(device)?;
            let layout = exporter.source.probe_layout()?;
            match exporter.source.allocate(&exporter.images, Size::new(1, 1), &layout) {
                Ok((_memory, image)) => {
                    exporter.images.destroy(image);
                    Some(exporter)
                }
                Err(error) => {
                    tracing::info!(
                        target: log_target::GRAPHICS_BACKEND,
                        kind = ?platform::KIND,
                        error = %error.message,
                        "The EGL display imports no memory of this kind"
                    );
                    None
                }
            }
        }

        fn load(device: &Device) -> Option<Exporter> {
            let (egl, display) = device.display();
            let extensions = egl.query_string(Some(display), egl::EXTENSIONS).ok()?.to_string_lossy().into_owned();
            let has = |name: &str| extensions.split(' ').any(|extension| extension == name);
            if !has("EGL_KHR_image_base") {
                return None;
            }
            let lookup = |name: &str| egl.get_proc_address(name).map(|function| function as *const c_void);
            // SAFETY: each function has its extension's type.
            let images = unsafe {
                Images {
                    display: display.as_ptr(),
                    create_image: std::mem::transmute::<*const c_void, CreateImage>(lookup("eglCreateImageKHR")?),
                    destroy_image: std::mem::transmute::<*const c_void, DestroyImage>(lookup("eglDestroyImageKHR")?),
                    image_target_texture: std::mem::transmute::<*const c_void, ImageTargetTexture>(lookup(
                        "glEGLImageTargetTexture2DOES",
                    )?),
                }
            };
            let source = platform::Source::load(egl, display, has)?;
            Some(Exporter {
                images,
                source,
                #[cfg(target_os = "android")]
                fences: super::hardware_buffer::Fences::load(egl, display, has),
            })
        }

        #[cfg(target_os = "android")]
        pub(super) fn fences(&self) -> Option<&super::hardware_buffer::Fences> {
            self.fences.as_ref()
        }

        #[cfg(all(test, target_os = "android"))]
        pub(super) fn with_fences(&self, fences: super::hardware_buffer::Fences) -> Exporter {
            Exporter { images: self.images, source: self.source.clone(), fences: Some(fences) }
        }
    }

    impl PlatformExporter for Exporter {
        type Layout = platform::Layout;
        type Memory = platform::Memory;
        type Generation = GenerationBackend;

        const KIND: ExportKind = platform::KIND;
        const EXPOSES_GL_TEXTURE: bool = true;

        fn layout(&self, ring: &ExportedRing) -> Result<platform::Layout, Error> {
            self.source.layout(ring).ok_or_else(|| {
                Error::unsupported(format!("the EGL display can render into no {:?} of the ring", Self::KIND))
            })
        }

        fn sync_kinds(&self) -> SyncPlan {
            let kinds = SyncKinds::of(&[SyncKind::CpuComplete]);
            #[cfg(target_os = "android")]
            let kinds = if self.fences.is_some() { kinds.with(SyncKind::SyncFd) } else { kinds };
            SyncPlan { producer: kinds, consumer: kinds }
        }

        fn begin_generation(self: &Arc<Self>) -> Result<GenerationBackend, Error> {
            Ok(GenerationBackend { exporter: Arc::clone(self) })
        }
    }

    pub(super) struct GenerationBackend {
        exporter: Arc<Exporter>,
    }

    #[derive(Clone, Copy)]
    pub(super) struct BlitBackend;

    #[derive(Clone, Copy)]
    pub(super) struct BlitSlot;

    impl PlatformBlit for BlitBackend {
        type Slot = BlitSlot;
    }

    impl PlatformGeneration<platform::Layout, platform::Memory> for GenerationBackend {
        type Slot = *mut c_void;
        type Blit = BlitBackend;

        fn create_slot(
            &mut self,
            gl: &Gl,
            state: &mut State,
            layout: &platform::Layout,
            size: Size,
        ) -> Result<(platform::Memory, *mut c_void, TextureID), Error> {
            let images = &self.exporter.images;
            let (memory, image) = self.exporter.source.allocate(images, size, layout)?;
            // SAFETY: the context is current, and the image is of the
            // context's display.
            let texture = match unsafe { gl.create_texture() } {
                Ok(texture) => texture,
                Err(error) => {
                    images.destroy(image);
                    return Err(Error::failed(error));
                }
            };
            state.bind_texture(gl, 0, Some(texture));
            // SAFETY: as above, with the texture bound.
            unsafe {
                (images.image_target_texture)(glow::TEXTURE_2D, image);
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::NEAREST as i32);
            }
            state.bind_texture(gl, 0, None);
            Ok((memory, image, texture))
        }

        fn delete_slot(&mut self, gl: &Gl, state: &mut State, slot: *mut c_void, texture: TextureID) {
            delete_texture(gl, state, texture);
            // The image is the generation's, of its display; a texture over
            // it keeps its storage.
            self.exporter.images.destroy(slot);
        }

        fn drop_slot_without_context(&self, slot: *mut c_void) {
            self.exporter.images.destroy(slot);
        }

        fn blit_backend(&self) -> BlitBackend {
            BlitBackend
        }

        fn blit_slot(_slot: *mut c_void) -> BlitSlot {
            BlitSlot
        }
    }
}

/// The kinds of exported ring that sessions on `device` share their images
/// in: dmabufs on Linux and FreeBSD, hardware buffers on Android, and DXGI
/// shared textures on Windows, where the device can import and render into one.
#[must_use]
pub fn export_kinds(device: &Device) -> ExportKinds {
    if device.exporter().is_some() { ExportKinds::of(&[Exporter::KIND]) } else { ExportKinds::NONE }
}

/// The kind of `ring` that a session on `device` shares its images in.
///
/// Fails with [`ErrorKind::Unsupported`](mln_gfx::ErrorKind) when the
/// host takes no image of the kind the device exports, or the device can't
/// render into the ring's requested layout or options.
pub fn plan(device: &Device, ring: &ExportedRing) -> Result<ExportKind, Error> {
    if !ring.kinds.contains(Exporter::KIND) {
        return Err(Error::unsupported(format!("an OpenGL device here exports only {:?}", Exporter::KIND)));
    }
    let exporter = device
        .exporter()
        .ok_or_else(|| Error::unsupported(format!("this OpenGL device can't render into {:?}", Exporter::KIND)))?;
    exporter.layout(ring).map(|_| Exporter::KIND)
}

/// The kinds of sync with which the host waits for a frame, and the target
/// for the host's reads: a finished frame, since the host reads outside the
/// share group, and on Android a sync file, where the display has them.
#[must_use]
pub fn sync_kinds(device: &Device) -> SyncPlan {
    let default = SyncKinds::of(&[SyncKind::CpuComplete]);
    device.exporter().map_or(SyncPlan { producer: default, consumer: default }, |exporter| exporter.sync_kinds())
}

/// A slot's buffer, its backend import handle, and the texture over it with
/// the framebuffer that a frame's blit draws into.
struct SlotTexture {
    memory: Memory,
    backend: SlotBackend,
    texture: TextureID,
    framebuffer: FramebufferID,
    /// The texture that the blit copies the frame's depth and stencil into,
    /// when the ring keeps depth, which the framebuffer attaches.
    depth: Option<TextureID>,
}

/// A generation's GL objects and imported handles, which its tear-down deletes.
/// A generation dropped without it releases its buffers and platform handles
/// that need no context, and leaves its GL objects to the context.
pub struct Objects {
    slots: Vec<SlotTexture>,
    backend: Generation,
    /// The texture that frames render into, and the framebuffer that their
    /// blits read.
    canvas: Option<(TextureID, FramebufferID)>,
    /// The canvas's depth texture, when the ring keeps depth, which frames
    /// draw their depth into and blits read beside the canvas.
    canvas_depth: Option<TextureID>,
}

/// Deletes `texture`, of `gl`'s context, which is current, with the state
/// `state`. GL keeps it while the commands submitted so far use it.
pub(super) fn delete_texture(gl: &Gl, state: &mut State, texture: TextureID) {
    state.forget_texture(texture);
    // SAFETY: the caller's contract, and the texture is alive.
    unsafe { gl.delete_texture(texture) };
}

/// Deletes `framebuffer`, of `gl`'s context, which is current, with the
/// state `state`.
pub(super) fn delete_framebuffer(gl: &Gl, state: &mut State, framebuffer: FramebufferID) {
    state.forget_framebuffer(framebuffer);
    // SAFETY: the caller's contract, and the framebuffer is alive.
    unsafe { gl.delete_framebuffer(framebuffer) };
}

impl Objects {
    /// Deletes the GL objects, of `gl`'s context, which is current, with the
    /// state `state`, and releases the generation's backend handles.
    fn delete(&mut self, gl: &Gl, state: &mut State) {
        if let Some((texture, framebuffer)) = self.canvas.take() {
            delete_framebuffer(gl, state, framebuffer);
            delete_texture(gl, state, texture);
        }
        if let Some(texture) = self.canvas_depth.take() {
            delete_texture(gl, state, texture);
        }
        for slot in self.slots.drain(..) {
            delete_framebuffer(gl, state, slot.framebuffer);
            self.backend.delete_slot(gl, state, slot.backend, slot.texture);
            if let Some(depth) = slot.depth {
                delete_texture(gl, state, depth);
            }
        }
        self.backend.close();
    }
}

impl Drop for Objects {
    fn drop(&mut self) {
        for slot in self.slots.drain(..) {
            self.backend.drop_slot_without_context(slot.backend);
        }
    }
}

/// The framebuffer of `texture`, of `gl`'s context, which is current, with
/// the state `state`.
pub(super) fn framebuffer_of(gl: &Gl, state: &mut State, texture: TextureID) -> Result<FramebufferID, Error> {
    // SAFETY: the context is current, and the framebuffer is new; the
    // state's cache sees each binding.
    unsafe {
        let framebuffer = gl.create_framebuffer().map_err(Error::failed)?;
        state.bind_framebuffer(gl, Some(framebuffer));
        gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, Some(texture), 0);
        let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
        state.bind_framebuffer(gl, None);
        if status != glow::FRAMEBUFFER_COMPLETE {
            delete_framebuffer(gl, state, framebuffer);
            return Err(Error::failed(format!(
                "a {:?} makes no complete framebuffer: status {status:#x}",
                Exporter::KIND
            )));
        }
        Ok(framebuffer)
    }
}

impl Objects {
    /// Makes `depth` slots of buffers of `size` pixels of `layout`, the
    /// textures and framebuffers over them, and the canvas, with depth
    /// textures where the ring keeps depth, on `gl`'s context, which is
    /// current, with the state `state`. What fails leaves what was made, for
    /// [`delete`](Self::delete).
    fn make(
        &mut self,
        gl: &Gl,
        state: &mut State,
        layout: &Layout,
        depth: usize,
        size: Size,
        keep_depth: bool,
    ) -> Result<(), Error> {
        for _ in 0..depth {
            let (memory, slot_backend, texture) = self.backend.create_slot(gl, state, layout, size)?;
            if !self.backend.lock_slot(slot_backend) {
                self.backend.delete_slot(gl, state, slot_backend, texture);
                return Err(Error::failed(format!(
                    "a {:?} slot couldn't be locked for framebuffer setup",
                    Exporter::KIND
                )));
            }
            let framebuffer = framebuffer_of(gl, state, texture);
            let unlocked = self.backend.unlock_slot(slot_backend);
            let framebuffer = match framebuffer {
                Ok(framebuffer) if unlocked => framebuffer,
                Ok(framebuffer) => {
                    delete_framebuffer(gl, state, framebuffer);
                    self.backend.delete_slot(gl, state, slot_backend, texture);
                    return Err(Error::failed(format!(
                        "a {:?} slot couldn't be unlocked after framebuffer setup",
                        Exporter::KIND
                    )));
                }
                Err(error) => {
                    self.backend.delete_slot(gl, state, slot_backend, texture);
                    return Err(error);
                }
            };
            // Pushed first, so that the slot's objects go with the generation
            // when its depth texture fails.
            self.slots.push(SlotTexture { memory, backend: slot_backend, texture, framebuffer, depth: None });
            if keep_depth {
                let depth = depth_texture(gl, state, framebuffer, size)?;
                if let Some(slot) = self.slots.last_mut() {
                    slot.depth = Some(depth);
                }
            }
        }
        // SAFETY: the context is current.
        let canvas = unsafe { gl.create_texture() }.map_err(Error::failed)?;
        state.bind_texture(gl, 0, Some(canvas));
        // SAFETY: as above, with the canvas bound.
        unsafe {
            gl.tex_storage_2d(glow::TEXTURE_2D, 1, glow::RGBA8, size.width as i32, size.height as i32);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::NEAREST as i32);
        }
        state.bind_texture(gl, 0, None);
        let read = match framebuffer_of(gl, state, canvas) {
            Ok(read) => read,
            Err(error) => {
                delete_texture(gl, state, canvas);
                return Err(error);
            }
        };
        self.canvas = Some((canvas, read));
        if keep_depth {
            self.canvas_depth = Some(depth_texture(gl, state, read, size)?);
        }
        Ok(())
    }
}

/// The GL handles of one slot's exported buffer, for blitting frames into it.
pub struct ExportedSlot {
    texture: TextureID,
    framebuffer: FramebufferID,
    blit: BlitSlot,
    has_depth: bool,
}

/// A generation's canvas and slot framebuffers, which [`ExportedGlRing`] draws
/// into and blits upside down into the selected slot's buffer.
pub struct ExportedGlTextures {
    slots: Vec<ExportedSlot>,
    blit: BlitBackend,
    canvas: TextureID,
    read_framebuffer: FramebufferID,
    canvas_depth: Option<TextureID>,
    size: Size,
}

impl ExportedGlTextures {
    /// Copies the canvas into the buffer of `slot`, upside down, with its
    /// depth and stencil when the slot keeps them, on `gl`'s context, which
    /// is current, with the state `state`.
    fn blit(&self, gl: &Gl, state: &mut State, slot: usize) -> bool {
        let Some(slot) = self.slots.get(slot) else { return false };
        if !self.blit.lock(slot.blit) {
            return false;
        }
        let (width, height) = (self.size.width as i32, self.size.height as i32);
        state.bind_framebuffer(gl, Some(slot.framebuffer));
        state.set_scissor(gl, None);
        // SAFETY: the context is current, and both framebuffers are the
        // generation's, of its size.
        unsafe {
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(self.read_framebuffer));
            let mask = if slot.has_depth {
                glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT | glow::STENCIL_BUFFER_BIT
            } else {
                glow::COLOR_BUFFER_BIT
            };
            gl.blit_framebuffer(0, 0, width, height, 0, height, width, 0, mask, glow::NEAREST);
        }
        if BlitBackend::NEEDS_UNBIND {
            state.bind_framebuffer(gl, None);
        } else {
            // SAFETY: restores the read binding to the one `state`'s cache holds.
            unsafe { gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(slot.framebuffer)) };
        }
        self.blit.unlock(slot.blit)
    }
}

impl RingTextures for ExportedGlTextures {
    type Image = ExportedSlot;

    fn images(&self) -> &[ExportedSlot] {
        &self.slots
    }

    fn same_image(a: &ExportedSlot, b: &ExportedSlot) -> bool {
        a.texture == b.texture
    }

    fn size(&self) -> Size {
        self.size
    }

    fn has_depth(&self) -> bool {
        self.canvas_depth.is_some()
    }
}

/// What the next blit into a slot waits for: on Android, an imported native
/// sync fence for the host's reads of that slot.
#[cfg(target_os = "android")]
pub struct ConsumerWait(hardware_buffer::NativeSync);
#[cfg(not(target_os = "android"))]
type ConsumerWait = Infallible;

/// What a slot's last frame handed the host: on Android, the sync file that
/// the host waits on until it gives the slot back.
#[cfg(target_os = "android")]
type Handed = std::os::fd::OwnedFd;
#[cfg(not(target_os = "android"))]
type Handed = Infallible;

/// The ring backend of an [`ExportedTarget`] on OpenGL: it renders into the
/// generation's canvas, blits upside down into the slot's exported buffer at
/// frame end, and hands frames over with a finished frame or (on Android) a
/// sync file.
pub struct ExportedGlRing {
    #[cfg(target_os = "android")]
    exporter: Arc<Exporter>,
    #[cfg(target_os = "android")]
    producer: SyncKind,
    consumers: SyncKinds,
}

impl RingBackend for ExportedGlRing {
    type Gpu = GlGpu;
    type Renderer = RendererBackend;
    type Textures = ExportedGlTextures;
    type Wait = ConsumerWait;
    type Handed = Handed;

    fn new(backend: &mut RendererBackend, _textures: &ExportedGlTextures, producer: SyncKind) -> Result<Self, Error> {
        let device = backend.device().ok_or_else(|| Error::unsupported("an exported ring needs an OpenGL device"))?;
        let SyncPlan { producer: producers, consumer: consumers } = sync_kinds(device);
        if !producers.contains(producer) {
            return Err(Error::unsupported(format!(
                "an exported {:?} hands no frame over with {producer:?}",
                Exporter::KIND
            )));
        }
        #[cfg(target_os = "android")]
        let exporter = device
            .exporter()
            .ok_or_else(|| Error::unsupported(format!("the EGL display can't render into {:?}", Exporter::KIND)))?;
        Ok(ExportedGlRing {
            #[cfg(target_os = "android")]
            exporter,
            #[cfg(target_os = "android")]
            producer,
            consumers,
        })
    }

    fn check_replacement(&self, _current: &ExportedGlTextures, _next: &ExportedGlTextures) -> Result<(), Error> {
        Err(Error::unsupported("an exported ring's textures are resized, not replaced"))
    }

    fn targets(_gpu: &GlGpu, _textures: &ExportedGlTextures) -> Result<TargetFormats, Error> {
        Ok(TargetFormats { color: Some(COLOR), depth_stencil: Some(DEPTH_STENCIL) })
    }

    fn import(
        gpu: &mut GlGpu,
        textures: &ExportedGlTextures,
        _slot: usize,
        depth: bool,
    ) -> Result<TextureId, GpuError> {
        let (texture, label, format) = if depth {
            let depth =
                textures.canvas_depth.ok_or_else(|| GpuError::Invalid("the ring has no depth texture".to_owned()))?;
            (depth, "exported canvas depth", DEPTH_STENCIL)
        } else {
            (textures.canvas, "exported canvas", COLOR)
        };
        let desc = TextureDesc {
            label,
            size: textures.size,
            format,
            usage: TextureUsage { render_target: true, ..TextureUsage::default() },
            mipmapped: false,
        };
        Ok(gpu.import_texture(texture, &desc))
    }

    fn wait_for(&mut self, gpu: &mut GlGpu, consumer: ConsumerSync) -> Result<Option<ConsumerWait>, Error> {
        let kind = consumer.sync.kind;
        if !self.consumers.contains(kind) {
            return Err(Error::unsupported(format!("an exported ring waits for no {kind:?}")));
        }
        #[cfg(target_os = "android")]
        if kind == SyncKind::SyncFd {
            let file =
                consumer.sync_file.ok_or_else(|| Error::invalid_argument("a sync file release names no file"))?;
            let fences =
                self.exporter.fences().ok_or_else(|| Error::unsupported("the EGL display waits for no sync files"))?;
            let _current = gpu.enter();
            return Ok(Some(ConsumerWait(fences.import(file)?)));
        }
        #[cfg(not(target_os = "android"))]
        let _ = gpu;
        Ok(None)
    }

    fn prepare_submit(
        &mut self,
        gpu: &mut GlGpu,
        textures: &ExportedGlTextures,
        slot: Option<usize>,
        wait: Option<&ConsumerWait>,
    ) -> bool {
        let Some(slot) = slot else {
            return true;
        };
        let ok = {
            let mut current = gpu.enter();
            #[cfg(target_os = "android")]
            if let Some(wait) = wait
                && let Some(fences) = self.exporter.fences()
                && let Err(error) = fences.wait(&wait.0)
            {
                tracing::error!(target: log_target::RENDER, error = %error.message, "Waiting for the host's sync file failed");
                return false;
            }
            #[cfg(not(target_os = "android"))]
            let _ = wait;
            let (gl, state) = current.context_mut().parts();
            textures.blit(gl, state, slot)
        };
        if ok && textures.has_depth() {
            leave_host_depth(gpu);
        }
        ok
    }

    fn producer_sync(&mut self, gpu: &mut GlGpu) -> Option<(GpuSync, Option<Handed>)> {
        #[cfg(target_os = "android")]
        if self.producer == SyncKind::SyncFd {
            use std::os::fd::AsRawFd as _;
            let fences = self.exporter.fences()?;
            let mut current = gpu.enter();
            return match fences.signal(current.context_mut().gl()) {
                Ok(file) => {
                    let handle = file.as_raw_fd() as u64;
                    Some((GpuSync { kind: SyncKind::SyncFd, handle, value: 0 }, Some(file)))
                }
                Err(error) => {
                    tracing::error!(target: log_target::RENDER, error = %error.message, "Handing an exported frame over failed");
                    None
                }
            };
        }
        #[cfg(not(target_os = "android"))]
        let _ = gpu;
        None
    }
}

/// Frames drawn into buffers of the target's own, and queued for the host to
/// acquire.
///
/// The target's tear-down deletes its GL objects. A target dropped without
/// it destroys its buffers, and leaves its GL objects to the backend's
/// context.
pub type ExportedTarget = ring::ExportedTarget<GlExporter>;

/// An [`ExportedTarget`]'s part on OpenGL: it allocates each generation's
/// exported buffers, their imported GL handles, textures, framebuffers, and
/// canvas.
pub struct GlExporter {
    exporter: Arc<Exporter>,
    layout: Layout,
    depth: usize,
    keep_depth: bool,
}

impl ring::Exporter for GlExporter {
    type Ring = ExportedGlRing;
    type Images = Objects;

    /// Fails with [`ErrorKind::Unsupported`](mln_gfx::ErrorKind) when the
    /// device can't export `kind`, a ring's layout or `producer`.
    fn new(
        backend: &mut RendererBackend,
        ring: &ExportedRing,
        kind: ExportKind,
        producer: SyncKind,
    ) -> Result<GlExporter, Error> {
        if kind != Exporter::KIND {
            return Err(Error::unsupported(format!("an OpenGL device here exports no {kind:?}")));
        }
        let device = backend.device().ok_or_else(|| Error::unsupported("an exported ring needs an OpenGL device"))?;
        if !sync_kinds(device).producer.contains(producer) {
            return Err(Error::unsupported(format!("an exported {kind:?} hands no frame over with {producer:?}")));
        }
        let exporter = device
            .exporter()
            .ok_or_else(|| Error::unsupported(format!("this OpenGL device can't render into {kind:?}")))?;
        let layout = exporter.layout(ring)?;
        Ok(GlExporter { exporter, layout, depth: ring.depth, keep_depth: ring.keep_depth })
    }

    /// Fails with [`ErrorKind::Failed`](mln_gfx::ErrorKind) when a buffer or
    /// its GL objects can't be made.
    fn allocate(&self, backend: &mut RendererBackend, size: Size) -> Result<(Objects, ExportedGlTextures), Error> {
        let mut gpu = mln_gfx::RendererBackend::gpu(backend);
        let mut current = gpu.enter();
        let generation = self.exporter.begin_generation()?;
        let (gl, state) = current.context_mut().parts();
        let mut objects = Objects { slots: Vec::new(), backend: generation, canvas: None, canvas_depth: None };
        if let Err(error) = objects.make(gl, state, &self.layout, self.depth, size, self.keep_depth) {
            objects.delete(gl, state);
            return Err(error);
        }
        let Some((canvas, read_framebuffer)) = objects.canvas else {
            objects.delete(gl, state);
            return Err(Error::failed("the exported ring has no canvas"));
        };
        let blit = objects.backend.blit_backend();
        let slots = objects
            .slots
            .iter()
            .map(|slot| ExportedSlot {
                texture: slot.texture,
                framebuffer: slot.framebuffer,
                blit: Generation::blit_slot(slot.backend),
                has_depth: slot.depth.is_some(),
            })
            .collect();
        let textures =
            ExportedGlTextures { slots, blit, canvas, read_framebuffer, canvas_depth: objects.canvas_depth, size };
        Ok((objects, textures))
    }

    fn release_images(gpu: &mut GlGpu, mut objects: Objects) {
        let mut current = gpu.enter();
        let (gl, state) = current.context_mut().parts();
        objects.delete(gl, state);
    }

    /// The buffer of the frame at `slot`, its GL texture over it where the
    /// backend keeps the texture usable while acquired, and its depth texture
    /// when the ring keeps depth: upside down from OpenGL's rows, as the
    /// buffer's readers take them. The depth stays on the device: a dmabuf or
    /// hardware buffer holds no depth format.
    fn frame(&self, objects: &Objects, textures: &ExportedGlTextures, slot: usize) -> Option<ExportedFrame> {
        objects.slots.get(slot).map(|texture| ExportedFrame {
            size: textures.size,
            image: PlatformMemory::exported(&texture.memory, &self.layout),
            texture: Exporter::EXPOSES_GL_TEXTURE.then(|| NativeTexture::OpenGl {
                texture: texture.texture.0.get(),
                target: glow::TEXTURE_2D,
                internal_format: 0,
            }),
            depth: texture.depth.map(|depth| FrameDepth {
                texture: NativeTexture::OpenGl {
                    texture: depth.0.get(),
                    target: glow::TEXTURE_2D,
                    internal_format: glow::DEPTH24_STENCIL8,
                },
                export: None,
            }),
        })
    }
}

/// A `GL_DEPTH24_STENCIL8` texture of `size`, attached to `framebuffer`: a
/// canvas's, which frames draw into and blits read, or a slot's, which blits
/// copy into, on `gl`'s context, which is current, with the state `state`.
fn depth_texture(gl: &Gl, state: &mut State, framebuffer: FramebufferID, size: Size) -> Result<TextureID, Error> {
    // SAFETY: the context is current (the caller's), and the texture is new;
    // the state's cache sees each binding.
    unsafe {
        let texture = gl.create_texture().map_err(Error::failed)?;
        state.bind_texture(gl, 0, Some(texture));
        gl.tex_storage_2d(glow::TEXTURE_2D, 1, glow::DEPTH24_STENCIL8, size.width as i32, size.height as i32);
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::NEAREST as i32);
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, glow::NEAREST as i32);
        state.bind_texture(gl, 0, None);
        state.bind_framebuffer(gl, Some(framebuffer));
        gl.framebuffer_texture_2d(
            glow::FRAMEBUFFER,
            glow::DEPTH_STENCIL_ATTACHMENT,
            glow::TEXTURE_2D,
            Some(texture),
            0,
        );
        let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
        state.bind_framebuffer(gl, None);
        if status != glow::FRAMEBUFFER_COMPLETE {
            delete_texture(gl, state, texture);
            return Err(Error::failed(format!("a depth texture makes no complete framebuffer: status {status:#x}")));
        }
        Ok(texture)
    }
}

#[cfg(all(test, target_os = "android"))]
mod android_tests {
    use std::ffi::c_void;
    use std::os::fd::{AsRawFd as _, OwnedFd};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use glow::HasContext as _;
    use khronos_egl as egl;
    use mln_gfx::ring::{Exporter as _, RingBackend as _};
    use mln_gfx::{
        ConsumerSync, ExportKind, ExportKinds, ExportedRing, GpuSync, RendererBackend as _, Size, SyncKind, SyncKinds,
    };
    use parking_lot::Mutex;

    use super::hardware_buffer::Fences;
    use super::{ExportedGlRing, GlExporter};
    use crate::renderer_backend::RendererBackend;
    use crate::{Device, DeviceOptions};

    #[derive(Debug, PartialEq, Eq)]
    enum FenceOp {
        Create,
        Wait,
        Destroy,
    }

    static FENCE_OPS: Mutex<Vec<FenceOp>> = Mutex::new(Vec::new());
    static FAIL_WAIT: AtomicBool = AtomicBool::new(false);
    static FAKE_SYNC_SENTINEL: u8 = 0;

    unsafe extern "system" fn fake_create(
        _display: *mut c_void,
        _kind: egl::Enum,
        attributes: *const egl::Int,
    ) -> *mut c_void {
        // Close the sync fd that `eglCreateSyncKHR` takes ownership of.
        // SAFETY: `Fences::import` passes `[EGL_SYNC_NATIVE_FENCE_FD_ANDROID, fd, EGL_NONE]`.
        let fd = unsafe { *attributes.add(1) };
        // SAFETY: `fd` is an open descriptor handed over by `Fences::import`.
        unsafe { libc::close(fd) };
        FENCE_OPS.lock().push(FenceOp::Create);
        (&raw const FAKE_SYNC_SENTINEL).cast_mut().cast()
    }

    unsafe extern "system" fn fake_wait(_display: *mut c_void, _sync: *mut c_void, _flags: egl::Int) -> egl::Int {
        FENCE_OPS.lock().push(FenceOp::Wait);
        if FAIL_WAIT.load(Ordering::Relaxed) { egl::FALSE as egl::Int } else { egl::TRUE as egl::Int }
    }

    unsafe extern "system" fn fake_destroy(_display: *mut c_void, _sync: *mut c_void) -> egl::Boolean {
        FENCE_OPS.lock().push(FenceOp::Destroy);
        egl::TRUE
    }

    unsafe extern "system" fn fake_dup(_display: *mut c_void, _sync: *mut c_void) -> egl::Int {
        -1
    }

    fn clear_framebuffer(gpu: &mut crate::gpu::GlGpu, framebuffer: crate::types::FramebufferID, rgba: [f32; 4]) {
        let mut current = gpu.enter();
        let (gl, state) = current.context_mut().parts();
        state.bind_framebuffer(gl, Some(framebuffer));
        state.set_scissor(gl, None);
        // SAFETY: context is current and `framebuffer` is complete.
        unsafe {
            gl.clear_color(rgba[0], rgba[1], rgba[2], rgba[3]);
            gl.clear(glow::COLOR_BUFFER_BIT);
        }
        state.bind_framebuffer(gl, None);
    }

    fn read_pixel(gpu: &mut crate::gpu::GlGpu, framebuffer: crate::types::FramebufferID) -> [u8; 4] {
        let mut pixel = [0u8; 4];
        let mut current = gpu.enter();
        let (gl, state) = current.context_mut().parts();
        state.bind_framebuffer(gl, Some(framebuffer));
        // SAFETY: context is current and `pixel` holds one RGBA8 pixel.
        unsafe {
            gl.read_pixels(0, 0, 1, 1, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelPackData::Slice(Some(&mut pixel)));
        }
        state.bind_framebuffer(gl, None);
        pixel
    }

    // Releasing slot 0 with a pending sync fd imports it without calling
    // `eglWaitSyncKHR`; slot 1 can blit and submit while slot 0's fence is
    // pending, and `eglWaitSyncKHR` runs BEFORE blitting slot 0 (failing the
    // wait prevents the blit from overwriting slot 0).
    #[test]
    fn exported_gl_ring_defers_consumer_sync_fd_wait_until_slot_reuse() {
        let device = Device::with_options(DeviceOptions::default()).expect("Android EGL device");
        let mut backend = RendererBackend::new(&device).expect("Android GL renderer backend");
        let Some(base_exporter) = backend.device().and_then(Device::exporter) else {
            eprintln!("skipped: the OpenGL device exports no hardware buffers");
            return;
        };
        let ring_desc = ExportedRing {
            kinds: ExportKinds::of(&[ExportKind::AndroidHardwareBuffer]),
            depth: 2,
            dma_buf_formats: Vec::new(),
            android_hardware_buffer_usage: 0,
            keep_depth: false,
        };
        let gl_exporter =
            GlExporter::new(&mut backend, &ring_desc, ExportKind::AndroidHardwareBuffer, SyncKind::CpuComplete)
                .expect("gl exporter");
        let (objects, textures) = gl_exporter.allocate(&mut backend, Size::new(8, 8)).expect("allocate ring");

        FENCE_OPS.lock().clear();
        FAIL_WAIT.store(false, Ordering::Relaxed);
        let fake_exporter =
            Arc::new(base_exporter.with_fences(Fences::fake(fake_create, fake_destroy, fake_wait, fake_dup)));
        let mut ring = ExportedGlRing {
            exporter: fake_exporter,
            producer: SyncKind::CpuComplete,
            consumers: SyncKinds::of(&[SyncKind::CpuComplete, SyncKind::SyncFd]),
        };

        let mut gpu = backend.gpu();

        // Seed slot 0 with red pixels, then draw green into the shared canvas.
        clear_framebuffer(&mut gpu, textures.read_framebuffer, [1.0, 0.0, 0.0, 1.0]);
        assert!(ring.prepare_submit(&mut gpu, &textures, Some(0), None));
        assert_eq!(read_pixel(&mut gpu, textures.slots[0].framebuffer), [255, 0, 0, 255]);
        clear_framebuffer(&mut gpu, textures.read_framebuffer, [0.0, 1.0, 0.0, 1.0]);

        // 1. Releasing slot 0 imports the fence without stalling the GL queue.
        let (reader, _writer) = std::io::pipe().expect("pipe");
        let file = OwnedFd::from(reader);
        let consumer = ConsumerSync {
            sync: GpuSync { kind: SyncKind::SyncFd, handle: file.as_raw_fd() as u64, value: 0 },
            sync_file: Some(file),
        };
        let slot0_wait = ring.wait_for(&mut gpu, consumer).expect("import sync fd").expect("deferred wait");
        assert_eq!(*FENCE_OPS.lock(), [FenceOp::Create]);

        // 2. Submitting slot 1 blits green without waiting on slot 0's pending fence.
        assert!(ring.prepare_submit(&mut gpu, &textures, Some(1), None));
        assert_eq!(*FENCE_OPS.lock(), [FenceOp::Create]);
        assert_eq!(read_pixel(&mut gpu, textures.slots[1].framebuffer), [0, 255, 0, 255]);

        // 3. A failing wait on slot 0 aborts BEFORE the blit, leaving slot 0 red.
        FAIL_WAIT.store(true, Ordering::Relaxed);
        assert!(!ring.prepare_submit(&mut gpu, &textures, Some(0), Some(&slot0_wait)));
        assert_eq!(*FENCE_OPS.lock(), [FenceOp::Create, FenceOp::Wait]);
        assert_eq!(read_pixel(&mut gpu, textures.slots[0].framebuffer), [255, 0, 0, 255]);

        // 4. A succeeding wait on slot 0 runs before the blit and updates slot 0 to green.
        FAIL_WAIT.store(false, Ordering::Relaxed);
        assert!(ring.prepare_submit(&mut gpu, &textures, Some(0), Some(&slot0_wait)));
        assert_eq!(*FENCE_OPS.lock(), [FenceOp::Create, FenceOp::Wait, FenceOp::Wait]);
        assert_eq!(read_pixel(&mut gpu, textures.slots[0].framebuffer), [0, 255, 0, 255]);

        // 5. Dropping the consumed wait destroys the `EGLSyncKHR`.
        drop(slot0_wait);
        assert_eq!(*FENCE_OPS.lock(), [FenceOp::Create, FenceOp::Wait, FenceOp::Wait, FenceOp::Destroy]);

        GlExporter::release_images(&mut gpu, objects);
    }
}
