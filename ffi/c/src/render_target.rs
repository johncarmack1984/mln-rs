//! `render_target.h`: the targets that sessions render into, and what every
//! render target shares.

use core::ffi::c_void;
use core::ptr::NonNull;

use ::mln_runtime::{
    BorrowedRing, DmaBufFormat, ExportKind, ExportKinds, ExportedRing, RenderSessionState, RenderTarget, Surface,
    SurfaceType,
};
use mln_style::error::ErrorKind;
use mln_style::size::Size;
use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle, WindowHandle,
};

use crate::completion::{self, PendingCompletion, Plain};
use crate::error::Error;
use crate::generated::types::{
    MLN_RENDER_TARGET_KIND_ANDROID_WINDOW, MLN_RENDER_TARGET_KIND_D3D12_BORROWED_TEXTURES,
    MLN_RENDER_TARGET_KIND_D3D12_COMPOSITION, MLN_RENDER_TARGET_KIND_EXPORTED_RING,
    MLN_RENDER_TARGET_KIND_METAL_BORROWED_TEXTURES, MLN_RENDER_TARGET_KIND_METAL_LAYER,
    MLN_RENDER_TARGET_KIND_OFFSCREEN, MLN_RENDER_TARGET_KIND_OHOS_WINDOW,
    MLN_RENDER_TARGET_KIND_OPEN_GL_BORROWED_TEXTURES, MLN_RENDER_TARGET_KIND_OPEN_GL_SURFACE,
    MLN_RENDER_TARGET_KIND_VULKAN_BORROWED_TEXTURES, MLN_RENDER_TARGET_KIND_VULKAN_SURFACE,
    MLN_RENDER_TARGET_KIND_WAYLAND_SURFACE, MLN_RENDER_TARGET_KIND_WEB_CANVAS,
    MLN_RENDER_TARGET_KIND_WEB_GL_BORROWED_TEXTURES, MLN_RENDER_TARGET_KIND_WIN32_WINDOW,
    MLN_RENDER_TARGET_KIND_XLIB_WINDOW, mln_completion, mln_diagnostic, mln_gpu_device, mln_logical_extent,
    mln_logical_size, mln_map, mln_render_attach_options, mln_render_target, mln_status,
};
use crate::{abi, acquired_frame, gpu_device, map, render_session};

/// The pixels that a logical extent covers, by the rule the runtime sizes
/// its targets by ([`LogicalExtent::physical_size`](::mln_runtime::LogicalExtent::physical_size)).
pub(crate) fn physical_size(extent: mln_logical_extent) -> Result<(u32, u32), Error> {
    let mln_logical_extent { width, height, scale_factor } = extent;
    if width == 0 || height == 0 || !scale_factor.is_finite() || scale_factor <= 0.0 {
        return Err(Error::invalid_argument("extent dimensions and scale_factor must be positive"));
    }
    let size = ::mln_runtime::LogicalExtent::new(Size::new(width, height), scale_factor)
        .physical_size()
        .ok_or_else(|| Error::invalid_argument("scaled extent dimensions are too large"))?;
    Ok((size.width, size.height))
}

// MARK: - Targets

/// A caller's checked `mln_render_target`.
enum Target {
    Offscreen(Size),
    /// A window or layer, of a type that this library presents to.
    Surface {
        size: Size,
        kind: SurfaceType,
        surface: WindowSurface,
    },
    /// The host's surface, which only a device of the host's instance or
    /// share group presents to. Apple builds have neither kind.
    #[cfg_attr(
        not(any(backend_vulkan, backend_gl)),
        expect(dead_code, reason = "builds without Vulkan or EGL present to no host surface")
    )]
    HostSurface {
        size: Size,
        surface: Surface,
    },
    /// A ring of the host's textures. The browser WebGPU build takes none yet.
    #[cfg_attr(
        all(target_family = "wasm", not(feature = "gl")),
        expect(dead_code, reason = "the browser WebGPU build takes no ring of the host's textures")
    )]
    Borrowed {
        size: Size,
        ring: PendingRing,
    },
    /// A ring of the library's images, which it exports.
    Exported {
        size: Size,
        ring: ExportedRing,
    },
    /// A canvas of the browser build's.
    #[cfg(target_family = "wasm")]
    WebCanvas {
        size: Size,
        surface: Surface,
    },
    /// What shows a D3D12 composition swap chain.
    #[cfg(backend_d3d12)]
    Composition {
        size: Size,
        composition: PendingComposition,
    },
    /// A target that this library doesn't render to.
    Unsupported(&'static str),
}

/// A window or layer target's surface, which the call makes once the handles
/// it names check out: until then, a window that a stale handle's call would
/// never use may be no window at all.
enum WindowSurface {
    Ready(Surface),
    /// An Android window, which the surface takes its own reference to.
    #[cfg(target_os = "android")]
    Android(NonNull<c_void>),
    /// An `OpenHarmony` window, which the surface takes its own reference to.
    #[cfg(target_env = "ohos")]
    Ohos(NonNull<c_void>),
    /// A `CAMetalLayer`, which the surface retains.
    #[cfg(backend_metal)]
    MetalLayer(NonNull<c_void>),
}

impl WindowSurface {
    /// The surface.
    ///
    /// Fails with an invalid argument for a pointer that `OpenHarmony` finds
    /// is no `OHNativeWindow`.
    ///
    /// # Safety
    ///
    /// An Android or `OpenHarmony` window or a Metal layer is the host's live
    /// object, which the header's contract keeps alive through the call.
    #[cfg_attr(not(target_env = "ohos"), expect(clippy::unnecessary_wraps, reason = "OpenHarmony's checks the window"))]
    unsafe fn into_surface(self) -> Result<Surface, Error> {
        match self {
            WindowSurface::Ready(surface) => Ok(surface),
            #[cfg(target_os = "android")]
            // SAFETY: the caller's contract; the surface keeps its own
            // reference from here on.
            WindowSurface::Android(window) => Ok(Surface::window(unsafe { crate::android::Window::acquire(window) })),
            #[cfg(target_env = "ohos")]
            // SAFETY: the caller's contract; the surface keeps its own
            // reference from here on.
            WindowSurface::Ohos(window) => unsafe { OhosWindow::reference(window) }.map(Surface::window),
            #[cfg(backend_metal)]
            // SAFETY: as above.
            WindowSurface::MetalLayer(layer) => Ok(Surface::metal_layer(unsafe { mln_mtl::Layer::from_raw(layer) })),
        }
    }
}

/// A borrowed ring, which the call takes once the handles it names check
/// out: until then, textures that a stale handle's call would never use may
/// be no textures at all.
#[cfg_attr(
    all(target_family = "wasm", not(feature = "gl")),
    expect(dead_code, reason = "the browser WebGPU build takes no ring of the host's textures")
)]
enum PendingRing {
    /// A ring of Vulkan images or OpenGL/WebGL2 textures, which are handles
    /// rather than native refcounted objects.
    #[cfg_attr(
        all(
            not(any(backend_vulkan, backend_gl)),
            not(all(target_family = "wasm", feature = "gl")),
            not(all(target_family = "wasm", not(feature = "gl")))
        ),
        expect(
            dead_code,
            reason = "builds without Vulkan or OpenGL take only Metal textures or D3D12 resources, which the ring \
                      retains once the call's handles check out"
        )
    )]
    Ready(BorrowedRing),
    /// Metal textures, which the ring retains.
    #[cfg(backend_metal)]
    Metal { textures: Vec<NonNull<c_void>>, depth: Vec<NonNull<c_void>>, physical: mln_gfx::Size },
    /// D3D12 resources, which the ring references, and their states.
    #[cfg(backend_d3d12)]
    D3d12 {
        textures: Vec<NonNull<c_void>>,
        depth: Vec<NonNull<c_void>>,
        physical: mln_gfx::Size,
        state: u32,
        depth_state: u32,
    },
}

impl PendingRing {
    /// The ring.
    ///
    /// # Safety
    ///
    /// Metal textures are the host's live `id<MTLTexture>`s, which the
    /// header's contract keeps alive through the call.
    unsafe fn into_ring(self) -> BorrowedRing {
        match self {
            PendingRing::Ready(ring) => ring,
            #[cfg(backend_metal)]
            // SAFETY: the caller's contract; the ring keeps its own
            // references from here on.
            PendingRing::Metal { textures, depth, physical } => {
                BorrowedRing::metal(unsafe { mln_mtl::BorrowedTextures::from_raw(&textures, &depth, physical) })
            }
            #[cfg(backend_d3d12)]
            PendingRing::D3d12 { textures, depth, physical, state, depth_state } => {
                use mln_d3d12::windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_STATES, ID3D12Resource};
                use mln_d3d12::windows::core::Interface as _;
                let resources = |pointers: &[NonNull<c_void>]| {
                    pointers
                        .iter()
                        .filter_map(|pointer| {
                            let raw = pointer.as_ptr();
                            // SAFETY: the caller's contract; the clones are
                            // the ring's references from here on.
                            unsafe { ID3D12Resource::from_raw_borrowed(&raw) }.cloned()
                        })
                        .collect()
                };
                BorrowedRing::d3d12(mln_d3d12::BorrowedTextures {
                    textures: resources(&textures),
                    size: physical,
                    state: D3D12_RESOURCE_STATES(state as i32),
                    depth_textures: resources(&depth),
                    depth_state: D3D12_RESOURCE_STATES(depth_state as i32),
                })
            }
        }
    }
}

/// A D3D12 composition target's visual or panel, which the surface
/// references once the call's handles check out.
#[cfg(backend_d3d12)]
struct PendingComposition {
    kind: crate::generated::types::mln_d3d12_composition_kind,
    object: NonNull<c_void>,
}

#[cfg(backend_d3d12)]
impl PendingComposition {
    /// The surface of a composition swap chain that the object shows.
    ///
    /// Fails with an invalid argument for a `SwapChainPanel` that isn't one.
    ///
    /// # Safety
    ///
    /// The object is the host's live COM object, which the header's contract
    /// keeps alive through the call.
    unsafe fn into_surface(self) -> Result<Surface, Error> {
        let composition = if self.kind == crate::generated::types::MLN_D3D12_COMPOSITION_KIND_VISUAL {
            // SAFETY: the caller's contract.
            unsafe { mln_d3d12::Composition::from_visual(self.object.as_ptr()) }
        } else {
            // SAFETY: the caller's contract.
            unsafe { mln_d3d12::Composition::from_swap_chain_panel(self.object.as_ptr()) }
        }?;
        Ok(Surface::d3d12_composition(composition))
    }
}

impl Target {
    fn size(&self) -> Option<Size> {
        match self {
            Target::Offscreen(size)
            | Target::Surface { size, .. }
            | Target::HostSurface { size, .. }
            | Target::Borrowed { size, .. }
            | Target::Exported { size, .. } => Some(*size),
            #[cfg(target_family = "wasm")]
            Target::WebCanvas { size, .. } => Some(*size),
            #[cfg(backend_d3d12)]
            Target::Composition { size, .. } => Some(*size),
            Target::Unsupported(_) => None,
        }
    }
}

/// A borrowed ring's textures: `count` of them at `textures`, from one to
/// `MLN_TEXTURE_RING_MAX_DEPTH`, distinct by `key`, of a positive size.
///
/// # Safety
///
/// `textures` is null or points to `count` readable entries.
unsafe fn ring_textures<'a, T, K: PartialEq>(
    textures: *const T,
    count: usize,
    width: u32,
    height: u32,
    name: &str,
    key: impl Fn(&T) -> K,
) -> Result<&'a [T], Error> {
    if textures.is_null() || count == 0 {
        return Err(Error::invalid_argument(format!("{name} needs at least one texture")));
    }
    if count > crate::generated::types::MLN_TEXTURE_RING_MAX_DEPTH as usize {
        return Err(Error::invalid_argument(format!("{name} has more textures than MLN_TEXTURE_RING_MAX_DEPTH")));
    }
    if width == 0 || height == 0 {
        return Err(Error::invalid_argument(format!("{name} physical texture dimensions must be positive")));
    }
    // SAFETY: the caller's contract.
    let textures = unsafe { core::slice::from_raw_parts(textures, count) };
    for (index, texture) in textures.iter().enumerate() {
        if textures[..index].iter().any(|earlier| key(earlier) == key(texture)) {
            return Err(Error::invalid_argument(format!("{name} must name distinct textures")));
        }
    }
    Ok(textures)
}

/// A borrowed ring's depth textures: none, or `count` at `textures`, one for
/// each of `colors`.
///
/// # Safety
///
/// `textures` is null or points to `count` readable entries.
unsafe fn depth_textures<'a, T, C>(
    textures: *const T,
    count: usize,
    colors: &[C],
    name: &str,
) -> Result<&'a [T], Error> {
    if count == 0 {
        return Ok(&[]);
    }
    if textures.is_null() || count != colors.len() {
        return Err(Error::invalid_argument(format!("{name} needs one depth texture for each texture, or none")));
    }
    // SAFETY: the caller's contract.
    Ok(unsafe { core::slice::from_raw_parts(textures, count) })
}

/// The ring of a caller's Vulkan images.
fn vulkan_ring(
    target: &crate::generated::types::mln_vulkan_borrowed_textures_target,
    name: &str,
) -> Result<Target, Error> {
    use crate::generated::types::{
        MLN_VULKAN_IMAGE_OWNER_EXTERNAL, MLN_VULKAN_IMAGE_OWNER_FOREIGN, MLN_VULKAN_IMAGE_OWNER_GRAPHICS_QUEUE,
    };
    // SAFETY: the header's contract for the textures array.
    let textures = unsafe {
        ring_textures(target.textures, target.texture_count, target.physical_width, target.physical_height, name, |t| {
            t.image
        })
    }?;
    if textures.iter().any(|texture| texture.image == 0 || texture.image_view == 0) {
        return Err(Error::invalid_argument(format!("{name} textures need an image and an image view")));
    }
    // VK_IMAGE_LAYOUT_UNDEFINED and VK_IMAGE_LAYOUT_PREINITIALIZED aren't
    // layouts that a render pass leaves.
    if target.format == 0 || target.final_layout == 0 || target.final_layout == 8 {
        return Err(Error::invalid_argument(format!("{name} needs a format and final_layout")));
    }
    let owner = match target.owner {
        MLN_VULKAN_IMAGE_OWNER_GRAPHICS_QUEUE | MLN_VULKAN_IMAGE_OWNER_EXTERNAL | MLN_VULKAN_IMAGE_OWNER_FOREIGN => {
            target.owner
        }
        _ => return Err(Error::invalid_argument(format!("{name}.owner is invalid"))),
    };
    // SAFETY: the header's contract for the depth textures array.
    let depth_textures = unsafe { depth_textures(target.depth_textures, target.depth_texture_count, textures, name) }?;
    if depth_textures.iter().any(|texture| texture.image == 0 || texture.image_view == 0) {
        return Err(Error::invalid_argument(format!("{name} depth textures need an image and an image view")));
    }
    if !depth_textures.is_empty()
        && (target.depth_format == 0 || target.depth_final_layout == 0 || target.depth_final_layout == 8)
    {
        return Err(Error::invalid_argument(format!("{name} needs a depth_format and depth_final_layout")));
    }
    let size = Size::new(target.logical_size.width, target.logical_size.height);
    #[cfg(backend_vulkan)]
    {
        use mln_vulkan::ash::vk::{self, Handle as _};
        let borrowed = |textures: &[crate::generated::types::mln_vulkan_borrowed_texture]| {
            textures
                .iter()
                .map(|texture| mln_vulkan::BorrowedImage {
                    image: vk::Image::from_raw(texture.image),
                    view: vk::ImageView::from_raw(texture.image_view),
                })
                .collect::<Vec<_>>()
        };
        let images = mln_vulkan::BorrowedImages {
            images: borrowed(textures),
            size: mln_gfx::Size::new(target.physical_width, target.physical_height),
            format: vk::Format::from_raw(target.format as i32),
            final_layout: vk::ImageLayout::from_raw(target.final_layout as i32),
            owner: match owner {
                MLN_VULKAN_IMAGE_OWNER_EXTERNAL => mln_vulkan::ImageOwner::External,
                MLN_VULKAN_IMAGE_OWNER_FOREIGN => mln_vulkan::ImageOwner::Foreign,
                _ => mln_vulkan::ImageOwner::GraphicsQueue,
            },
            depth: (!depth_textures.is_empty()).then(|| mln_vulkan::BorrowedDepth {
                images: borrowed(depth_textures),
                format: vk::Format::from_raw(target.depth_format as i32),
                final_layout: vk::ImageLayout::from_raw(target.depth_final_layout as i32),
            }),
        };
        Ok(Target::Borrowed { size, ring: PendingRing::Ready(BorrowedRing::vulkan(images)) })
    }
    #[cfg(not(backend_vulkan))]
    {
        let _ = (owner, size);
        Ok(Target::Unsupported("Vulkan targets are not supported by this build"))
    }
}

/// A caller's canvas: one of the browser build's, which presents to it.
fn web_canvas(
    size: Size,
    target: &crate::generated::types::mln_web_canvas_target,
    name: &str,
) -> Result<Target, Error> {
    // SAFETY: the header's contract for the view.
    let format = unsafe { crate::buffer::text(target.format, &format!("{name}.format")) }?;
    let format = match format {
        "" => None,
        format => Some(::mln_runtime::CanvasFormat::from_name(format).ok_or_else(|| {
            Error::invalid_argument(format!("{name}.format {format:?} isn't a format that a canvas takes"))
        })?),
    };
    if target.canvas == 0 {
        return Err(Error::invalid_argument(format!("{name}.canvas must not be 0")));
    }
    #[cfg(target_family = "wasm")]
    {
        let canvas = crate::web::required(target.canvas, &format!("{name}.canvas"))?;
        Ok(Target::WebCanvas { size, surface: Surface::web_canvas(canvas, format)? })
    }
    #[cfg(not(target_family = "wasm"))]
    {
        let _ = (size, format);
        Ok(Target::Unsupported("only the browser build presents to a canvas"))
    }
}

/// `pointer`, or an error that names it as `name` when it's null.
fn required<T>(pointer: *mut T, name: &str) -> Result<NonNull<T>, Error> {
    NonNull::new(pointer).ok_or_else(|| Error::invalid_argument(format!("{name} must not be null")))
}

/// A window by its handles, which the host keeps valid while a session uses
/// them, as the header's `mln_render_target` says.
struct HostWindow {
    window: RawWindowHandle,
    display: RawDisplayHandle,
}

// SAFETY: the handles name the host's window and display, which the backends
// use from the session's thread as the platforms allow; the host's contract
// keeps them alive.
unsafe impl Send for HostWindow {}
// SAFETY: as for `Send`; nothing here changes the handles.
unsafe impl Sync for HostWindow {}

impl HasWindowHandle for HostWindow {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        // SAFETY: the host keeps the window alive while the session uses it.
        Ok(unsafe { WindowHandle::borrow_raw(self.window) })
    }
}

impl HasDisplayHandle for HostWindow {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        // SAFETY: the host keeps the display alive while the session uses it.
        Ok(unsafe { DisplayHandle::borrow_raw(self.display) })
    }
}

/// A Win32 window's target, with the module that owns the window, which
/// Vulkan asks for.
#[cfg(all(windows, target_pointer_width = "64"))]
fn win32_window(size: Size, window: NonNull<c_void>) -> Target {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetWindowLongPtrW(window: isize, index: i32) -> isize;
    }
    const GWLP_HINSTANCE: i32 = -6;
    let Some(hwnd) = core::num::NonZeroIsize::new(window.as_ptr() as isize) else {
        return Target::Unsupported("a null window");
    };
    let mut handle = raw_window_handle::Win32WindowHandle::new(hwnd);
    // SAFETY: a plain query of the host's window.
    handle.hinstance = core::num::NonZeroIsize::new(unsafe { GetWindowLongPtrW(hwnd.get(), GWLP_HINSTANCE) });
    let window = HostWindow {
        window: RawWindowHandle::Win32(handle),
        display: RawDisplayHandle::Windows(raw_window_handle::WindowsDisplayHandle::new()),
    };
    Target::Surface { size, kind: SurfaceType::Win32, surface: WindowSurface::Ready(Surface::window(window)) }
}

/// An `OpenHarmony` window that the session holds a reference to, which it
/// drops once it lets go of the window.
#[cfg(target_env = "ohos")]
struct OhosWindow(NonNull<c_void>);

#[cfg(target_env = "ohos")]
#[link(name = "native_window")]
unsafe extern "C" {
    fn OH_NativeWindow_NativeObjectReference(object: *mut c_void) -> i32;
    fn OH_NativeWindow_NativeObjectUnreference(object: *mut c_void) -> i32;
}

// SAFETY: an `OHNativeWindow` is reference counted, and the backends use it
// from the session's thread, as OpenHarmony allows.
#[cfg(target_env = "ohos")]
unsafe impl Send for OhosWindow {}
// SAFETY: as for `Send`; nothing here changes the window.
#[cfg(target_env = "ohos")]
unsafe impl Sync for OhosWindow {}

#[cfg(target_env = "ohos")]
impl HasWindowHandle for OhosWindow {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        let handle = RawWindowHandle::OhosNdk(raw_window_handle::OhosNdkWindowHandle::new(self.0));
        // SAFETY: the reference keeps the window alive.
        Ok(unsafe { WindowHandle::borrow_raw(handle) })
    }
}

#[cfg(target_env = "ohos")]
impl HasDisplayHandle for OhosWindow {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        // SAFETY: OpenHarmony's display handle names nothing.
        Ok(unsafe { DisplayHandle::borrow_raw(RawDisplayHandle::Ohos(raw_window_handle::OhosDisplayHandle::new())) })
    }
}

#[cfg(target_env = "ohos")]
impl OhosWindow {
    /// Takes a reference to the host's window.
    ///
    /// Fails with an invalid argument for a pointer that `OpenHarmony` finds
    /// is no `OHNativeWindow`.
    ///
    /// # Safety
    ///
    /// `window` is the host's live window.
    unsafe fn reference(window: NonNull<c_void>) -> Result<OhosWindow, Error> {
        // SAFETY: the host's window, which OpenHarmony checks is a native
        // object.
        if unsafe { OH_NativeWindow_NativeObjectReference(window.as_ptr()) } != 0 {
            return Err(Error::invalid_argument("mln_ohos_window_target.window is no OHNativeWindow"));
        }
        Ok(OhosWindow(window))
    }
}

#[cfg(target_env = "ohos")]
impl Drop for OhosWindow {
    fn drop(&mut self) {
        // SAFETY: the reference that `ohos_window` took.
        unsafe { OH_NativeWindow_NativeObjectUnreference(self.0.as_ptr()) };
    }
}

/// An `OpenHarmony` window's target. The surface takes its own reference to
/// the window, as the header says, once the call's handles check out.
#[cfg(target_env = "ohos")]
fn ohos_window(size: Size, window: NonNull<c_void>) -> Target {
    Target::Surface { size, kind: SurfaceType::OhosNdk, surface: WindowSurface::Ohos(window) }
}

#[cfg(not(target_env = "ohos"))]
fn ohos_window(size: Size, window: NonNull<c_void>) -> Target {
    let _ = (size, window);
    Target::Unsupported("this platform has no OpenHarmony windows")
}

fn validated_logical_size(size: mln_logical_size, scale_factor: Option<f64>, name: &str) -> Result<Size, Error> {
    if size.width == 0 || size.height == 0 {
        return Err(Error::invalid_argument(format!("{name}.logical_size dimensions must be positive")));
    }
    if let Some(scale_factor) = scale_factor {
        physical_size(mln_logical_extent { width: size.width, height: size.height, scale_factor })?;
    }
    Ok(Size::new(size.width, size.height))
}

unsafe fn read_metal_borrowed_ring(
    size: Size,
    ring: crate::generated::types::mln_metal_borrowed_textures_target,
    name: &str,
) -> Result<Target, Error> {
    // SAFETY: caller's contract on the borrowed-textures target arrays.
    let textures = unsafe {
        ring_textures(ring.textures, ring.texture_count, ring.physical_width, ring.physical_height, name, |&t| t)?
    };
    // SAFETY: as above.
    let depth = unsafe { depth_textures(ring.depth_textures, ring.depth_texture_count, textures, name)? };
    if textures.iter().chain(depth).any(|texture| texture.is_null()) {
        return Err(Error::invalid_argument(format!("{name} textures must not be null")));
    }
    #[cfg(backend_metal)]
    {
        let pointers = |textures: &[*mut c_void]| textures.iter().filter_map(|&t| NonNull::new(t)).collect();
        let ring = PendingRing::Metal {
            textures: pointers(textures),
            depth: pointers(depth),
            physical: mln_gfx::Size::new(ring.physical_width, ring.physical_height),
        };
        Ok(Target::Borrowed { size, ring })
    }
    #[cfg(not(backend_metal))]
    {
        let _ = size;
        Ok(Target::Unsupported("Metal textures are not supported by this build"))
    }
}

unsafe fn read_gl_borrowed_ring(
    size: Size,
    ring: crate::generated::types::mln_open_gl_borrowed_textures_target,
    name: &str,
) -> Result<Target, Error> {
    // SAFETY: caller's contract on the borrowed-textures target arrays.
    let textures = unsafe {
        ring_textures(ring.textures, ring.texture_count, ring.physical_width, ring.physical_height, name, |&t| t)?
    };
    // SAFETY: as above.
    let depth = unsafe { depth_textures(ring.depth_textures, ring.depth_texture_count, textures, name)? };
    if textures.iter().chain(depth).any(|&texture| texture == 0) {
        return Err(Error::invalid_argument(format!("{name} textures must not be zero")));
    }
    // GL_TEXTURE_2D.
    if ring.target != 0x0DE1 {
        return Err(Error::invalid_argument(format!("{name}.target must be GL_TEXTURE_2D")));
    }
    #[cfg(backend_gl)]
    {
        let textures = mln_gl::BorrowedTextures {
            textures: textures.to_vec(),
            size: mln_gfx::Size::new(ring.physical_width, ring.physical_height),
            depth_textures: depth.to_vec(),
        };
        Ok(Target::Borrowed { size, ring: PendingRing::Ready(BorrowedRing::gl(textures)) })
    }
    #[cfg(not(backend_gl))]
    {
        let _ = size;
        Ok(Target::Unsupported("OpenGL textures of the host's are not supported by this build"))
    }
}

unsafe fn read_webgl_borrowed_ring(
    size: Size,
    ring: crate::generated::types::mln_web_gl_borrowed_textures_target,
    name: &str,
) -> Result<Target, Error> {
    // SAFETY: caller's contract on the borrowed-textures target arrays.
    let textures = unsafe {
        ring_textures(ring.textures, ring.texture_count, ring.physical_width, ring.physical_height, name, |&t| t)?
    };
    // SAFETY: as above.
    let depth = unsafe { depth_textures(ring.depth_textures, ring.depth_texture_count, textures, name)? };
    if textures.iter().chain(depth).any(|&texture| texture == 0) {
        return Err(Error::invalid_argument(format!("{name} textures must not be 0")));
    }
    for (index, texture) in depth.iter().enumerate() {
        if depth[..index].contains(texture) {
            return Err(Error::invalid_argument(format!("{name} must name distinct depth textures")));
        }
    }
    #[cfg(all(target_family = "wasm", feature = "gl"))]
    {
        use wasm_bindgen::JsCast as _;
        let resolve = |entries: &[crate::generated::types::mln_web_object], field: &str| {
            entries
                .iter()
                .map(|&entry| {
                    let value = crate::web::required(entry, field)?;
                    let texture = value
                        .dyn_into::<web_sys::WebGlTexture>()
                        .map_err(|_| Error::invalid_argument(format!("{field} must name a WebGLTexture")))?;
                    Ok(mln_gl::WebTexture::new(texture))
                })
                .collect::<Result<Vec<_>, Error>>()
        };
        let color = resolve(textures, &format!("{name}.textures"))?;
        for (index, texture) in color.iter().enumerate() {
            if color[..index].iter().any(|earlier| earlier == texture) {
                return Err(Error::invalid_argument(format!("{name} must name distinct textures")));
            }
        }
        let depth_textures = resolve(depth, &format!("{name}.depth_textures"))?;
        for (index, texture) in depth_textures.iter().enumerate() {
            if depth_textures[..index].iter().any(|earlier| earlier == texture) {
                return Err(Error::invalid_argument(format!("{name} must name distinct depth textures")));
            }
        }
        let textures = mln_gl::BorrowedTextures {
            textures: color,
            size: mln_gfx::Size::new(ring.physical_width, ring.physical_height),
            depth_textures,
        };
        Ok(Target::Borrowed { size, ring: PendingRing::Ready(BorrowedRing::gl(textures)) })
    }
    #[cfg(not(all(target_family = "wasm", feature = "gl")))]
    {
        let _ = size;
        Ok(Target::Unsupported("WebGL2 textures of the host's are not supported by this build"))
    }
}

unsafe fn read_d3d12_borrowed_ring(
    size: Size,
    ring: crate::generated::types::mln_d3d12_borrowed_textures_target,
    name: &str,
) -> Result<Target, Error> {
    // SAFETY: caller's contract on the borrowed-textures target arrays.
    let textures = unsafe {
        ring_textures(ring.textures, ring.texture_count, ring.physical_width, ring.physical_height, name, |&t| t)?
    };
    // SAFETY: as above.
    let depth = unsafe { depth_textures(ring.depth_textures, ring.depth_texture_count, textures, name)? };
    if textures.iter().chain(depth).any(|texture| texture.is_null()) {
        return Err(Error::invalid_argument(format!("{name} textures must not be null")));
    }
    #[cfg(backend_d3d12)]
    {
        let pointers = |textures: &[*mut c_void]| textures.iter().filter_map(|&t| NonNull::new(t)).collect();
        let ring = PendingRing::D3d12 {
            textures: pointers(textures),
            depth: pointers(depth),
            physical: mln_gfx::Size::new(ring.physical_width, ring.physical_height),
            state: ring.state,
            depth_state: ring.depth_state,
        };
        Ok(Target::Borrowed { size, ring })
    }
    #[cfg(not(backend_d3d12))]
    {
        let _ = size;
        Ok(Target::Unsupported("D3D12 textures are not supported by this build"))
    }
}

fn read_d3d12_composition(
    size: Size,
    composition: crate::generated::types::mln_d3d12_composition_target,
    name: &str,
) -> Result<Target, Error> {
    use crate::generated::types::{MLN_D3D12_COMPOSITION_KIND_SWAP_CHAIN_PANEL, MLN_D3D12_COMPOSITION_KIND_VISUAL};
    let object = required(composition.object, &format!("{name}.object"))?;
    if !matches!(composition.kind, MLN_D3D12_COMPOSITION_KIND_VISUAL | MLN_D3D12_COMPOSITION_KIND_SWAP_CHAIN_PANEL) {
        return Err(Error::invalid_argument(format!("{name}.kind is invalid")));
    }
    #[cfg(backend_d3d12)]
    {
        Ok(Target::Composition { size, composition: PendingComposition { kind: composition.kind, object } })
    }
    #[cfg(not(backend_d3d12))]
    {
        let _ = (size, object);
        Ok(Target::Unsupported("D3D12 composition swap chains are not supported by this build"))
    }
}

/// Checks a caller's target, whose size `scale_factor` scales, and makes the
/// runtime's surface of a window that the library presents to.
///
/// # Safety
///
/// `target` is null or points to a readable struct of the size it declares,
/// whose buffer views are readable.
unsafe fn read_target(target: *const mln_render_target, scale_factor: Option<f64>) -> Result<Target, Error> {
    // SAFETY: the caller's contract.
    let target = unsafe { abi::read_sized(target) }?;
    let checked = |logical, name| validated_logical_size(logical, scale_factor, name);
    // SAFETY: each arm reads the union variant named by `target.kind`.
    unsafe {
        match target.kind {
            MLN_RENDER_TARGET_KIND_OFFSCREEN => {
                let size = checked(target.data.offscreen.logical_size, "mln_offscreen_target")?;
                Ok(Target::Offscreen(size))
            }
            MLN_RENDER_TARGET_KIND_METAL_LAYER => {
                let name = "mln_metal_layer_target";
                let size = checked(target.data.metal_layer.logical_size, name)?;
                let layer = required(target.data.metal_layer.layer, &format!("{name}.layer"))?;
                Ok(metal_layer(size, layer))
            }
            MLN_RENDER_TARGET_KIND_WIN32_WINDOW => {
                let name = "mln_win32_window_target";
                let size = checked(target.data.win32_window.logical_size, name)?;
                let window = required(target.data.win32_window.window, &format!("{name}.window"))?;
                #[cfg(all(windows, target_pointer_width = "64"))]
                let target = win32_window(size, window);
                #[cfg(not(all(windows, target_pointer_width = "64")))]
                let target = {
                    let _ = (size, window);
                    Target::Unsupported("this platform has no Win32 windows")
                };
                Ok(target)
            }
            MLN_RENDER_TARGET_KIND_XLIB_WINDOW => {
                let name = "mln_xlib_window_target";
                let xlib = target.data.xlib_window;
                let size = checked(xlib.logical_size, name)?;
                let display = required(xlib.display, &format!("{name}.display"))?;
                if xlib.window == 0 {
                    return Err(Error::invalid_argument(format!("{name}.window must not be null")));
                }
                let window = HostWindow {
                    window: RawWindowHandle::Xlib(raw_window_handle::XlibWindowHandle::new(
                        xlib.window as core::ffi::c_ulong,
                    )),
                    display: RawDisplayHandle::Xlib(raw_window_handle::XlibDisplayHandle::new(Some(display), 0)),
                };
                Ok(Target::Surface {
                    size,
                    kind: SurfaceType::Xlib,
                    surface: WindowSurface::Ready(Surface::window(window)),
                })
            }
            MLN_RENDER_TARGET_KIND_WAYLAND_SURFACE => {
                let name = "mln_wayland_surface_target";
                let wayland = target.data.wayland_surface;
                let size = checked(wayland.logical_size, name)?;
                let display = required(wayland.display, &format!("{name}.display"))?;
                let surface = required(wayland.surface, &format!("{name}.surface"))?;
                let window = HostWindow {
                    window: RawWindowHandle::Wayland(raw_window_handle::WaylandWindowHandle::new(surface)),
                    display: RawDisplayHandle::Wayland(raw_window_handle::WaylandDisplayHandle::new(display)),
                };
                Ok(Target::Surface {
                    size,
                    kind: SurfaceType::Wayland,
                    surface: WindowSurface::Ready(Surface::window(window)),
                })
            }
            MLN_RENDER_TARGET_KIND_ANDROID_WINDOW => {
                let name = "mln_android_window_target";
                let size = checked(target.data.android_window.logical_size, name)?;
                let window = required(target.data.android_window.window, &format!("{name}.window"))?;
                #[cfg(target_os = "android")]
                {
                    Ok(Target::Surface { size, kind: SurfaceType::AndroidNdk, surface: WindowSurface::Android(window) })
                }
                #[cfg(not(target_os = "android"))]
                {
                    let _ = (size, window);
                    Ok(Target::Unsupported("this platform has no Android windows"))
                }
            }
            MLN_RENDER_TARGET_KIND_OHOS_WINDOW => {
                let name = "mln_ohos_window_target";
                let size = checked(target.data.ohos_window.logical_size, name)?;
                Ok(ohos_window(size, required(target.data.ohos_window.window, &format!("{name}.window"))?))
            }
            MLN_RENDER_TARGET_KIND_WEB_CANVAS => {
                let name = "mln_web_canvas_target";
                let size = checked(target.data.web_canvas.logical_size, name)?;
                web_canvas(size, &target.data.web_canvas, name)
            }
            MLN_RENDER_TARGET_KIND_VULKAN_SURFACE => {
                let name = "mln_vulkan_surface_target";
                let size = checked(target.data.vulkan_surface.logical_size, name)?;
                let surface = target.data.vulkan_surface.surface;
                if surface == 0 {
                    return Err(Error::invalid_argument(format!("{name}.surface must not be null")));
                }
                #[cfg(backend_vulkan)]
                {
                    let surface = Surface::vulkan(mln_vulkan::HostSurface::from_raw(surface));
                    Ok(Target::HostSurface { size, surface })
                }
                #[cfg(not(backend_vulkan))]
                {
                    let _ = size;
                    Ok(Target::Unsupported("Vulkan targets are not supported by this build"))
                }
            }
            MLN_RENDER_TARGET_KIND_OPEN_GL_SURFACE => {
                let name = "mln_open_gl_surface_target";
                let size = checked(target.data.open_gl_surface.logical_size, name)?;
                let surface = required(target.data.open_gl_surface.surface, &format!("{name}.surface"))?;
                #[cfg(all(backend_gl, unix))]
                {
                    let surface = Surface::gl(mln_gl::HostSurface::from_raw(surface));
                    Ok(Target::HostSurface { size, surface })
                }
                #[cfg(all(backend_gl, windows))]
                {
                    let surface = Surface::gl(mln_gl::HostSurface::from_hdc(surface));
                    Ok(Target::HostSurface { size, surface })
                }
                #[cfg(not(backend_gl))]
                {
                    let _ = (size, surface);
                    Ok(Target::Unsupported("OpenGL surfaces of the host's are not supported by this build"))
                }
            }
            MLN_RENDER_TARGET_KIND_METAL_BORROWED_TEXTURES => {
                let name = "mln_metal_borrowed_textures_target";
                let size = checked(target.data.metal_borrowed_textures.logical_size, name)?;
                read_metal_borrowed_ring(size, target.data.metal_borrowed_textures, name)
            }
            MLN_RENDER_TARGET_KIND_VULKAN_BORROWED_TEXTURES => {
                let name = "mln_vulkan_borrowed_textures_target";
                checked(target.data.vulkan_borrowed_textures.logical_size, name)?;
                vulkan_ring(&target.data.vulkan_borrowed_textures, name)
            }
            MLN_RENDER_TARGET_KIND_OPEN_GL_BORROWED_TEXTURES => {
                let name = "mln_open_gl_borrowed_textures_target";
                let size = checked(target.data.open_gl_borrowed_textures.logical_size, name)?;
                read_gl_borrowed_ring(size, target.data.open_gl_borrowed_textures, name)
            }
            MLN_RENDER_TARGET_KIND_WEB_GL_BORROWED_TEXTURES => {
                let name = "mln_web_gl_borrowed_textures_target";
                let size = checked(target.data.web_gl_borrowed_textures.logical_size, name)?;
                read_webgl_borrowed_ring(size, target.data.web_gl_borrowed_textures, name)
            }
            MLN_RENDER_TARGET_KIND_EXPORTED_RING => {
                let name = "mln_exported_ring_target";
                let size = checked(target.data.exported_ring.logical_size, name)?;
                exported_ring(size, &target.data.exported_ring, name)
            }
            MLN_RENDER_TARGET_KIND_D3D12_BORROWED_TEXTURES => {
                let name = "mln_d3d12_borrowed_textures_target";
                let size = checked(target.data.d3d12_borrowed_textures.logical_size, name)?;
                read_d3d12_borrowed_ring(size, target.data.d3d12_borrowed_textures, name)
            }
            MLN_RENDER_TARGET_KIND_D3D12_COMPOSITION => {
                let name = "mln_d3d12_composition_target";
                let size = checked(target.data.d3d12_composition.logical_size, name)?;
                read_d3d12_composition(size, target.data.d3d12_composition, name)
            }
            _ => Err(Error::invalid_argument("mln_render_target.kind is invalid")),
        }
    }
}

/// The export kinds of a set of `mln_gpu_export_kind_flag` bits.
pub(crate) fn export_kinds(flags: crate::generated::types::mln_gpu_export_kind_flags) -> ExportKinds {
    use crate::generated::types::{
        MLN_GPU_EXPORT_KIND_FLAG_ANDROID_HARDWARE_BUFFER, MLN_GPU_EXPORT_KIND_FLAG_DMA_BUF,
        MLN_GPU_EXPORT_KIND_FLAG_DXGI_SHARED_HANDLE, MLN_GPU_EXPORT_KIND_FLAG_IO_SURFACE,
        MLN_GPU_EXPORT_KIND_FLAG_OPAQUE_FD,
    };
    [
        (MLN_GPU_EXPORT_KIND_FLAG_IO_SURFACE, ExportKind::IoSurface),
        (MLN_GPU_EXPORT_KIND_FLAG_DMA_BUF, ExportKind::DmaBuf),
        (MLN_GPU_EXPORT_KIND_FLAG_ANDROID_HARDWARE_BUFFER, ExportKind::AndroidHardwareBuffer),
        (MLN_GPU_EXPORT_KIND_FLAG_DXGI_SHARED_HANDLE, ExportKind::DxgiSharedHandle),
        (MLN_GPU_EXPORT_KIND_FLAG_OPAQUE_FD, ExportKind::OpaqueFd),
    ]
    .into_iter()
    .filter(|(flag, _)| flags & flag != 0)
    .fold(ExportKinds::NONE, |kinds, (_, kind)| kinds.with(kind))
}

/// The `mln_gpu_export_kind_flag` bits of `kinds`.
pub(crate) fn export_flags(kinds: ExportKinds) -> crate::generated::types::mln_gpu_export_kind_flags {
    kinds.iter().map(|kind| 1 << (export_kind_value(kind) - 1)).fold(0, |flags, bit| flags | bit)
}

/// The `mln_gpu_export_kind` of `kind`.
pub(crate) fn export_kind_value(kind: ExportKind) -> crate::generated::types::mln_gpu_export_kind {
    use crate::generated::types::{
        MLN_GPU_EXPORT_KIND_ANDROID_HARDWARE_BUFFER, MLN_GPU_EXPORT_KIND_DMA_BUF,
        MLN_GPU_EXPORT_KIND_DXGI_SHARED_HANDLE, MLN_GPU_EXPORT_KIND_IO_SURFACE, MLN_GPU_EXPORT_KIND_OPAQUE_FD,
    };
    match kind {
        ExportKind::IoSurface => MLN_GPU_EXPORT_KIND_IO_SURFACE,
        ExportKind::DmaBuf => MLN_GPU_EXPORT_KIND_DMA_BUF,
        ExportKind::AndroidHardwareBuffer => MLN_GPU_EXPORT_KIND_ANDROID_HARDWARE_BUFFER,
        ExportKind::DxgiSharedHandle => MLN_GPU_EXPORT_KIND_DXGI_SHARED_HANDLE,
        ExportKind::OpaqueFd => MLN_GPU_EXPORT_KIND_OPAQUE_FD,
    }
}

/// A caller's exported ring.
///
/// # Safety
///
/// `ring.dma_buf_formats` is null or points to `dma_buf_format_count`
/// readable entries.
unsafe fn exported_ring(
    size: Size,
    ring: &crate::generated::types::mln_exported_ring_target,
    name: &str,
) -> Result<Target, Error> {
    use crate::generated::types::{MLN_GPU_EXPORT_KIND_FLAG_DMA_BUF, MLN_TEXTURE_RING_MAX_DEPTH};
    if ring.texture_count == 0 || ring.texture_count > MLN_TEXTURE_RING_MAX_DEPTH {
        return Err(Error::invalid_argument(format!(
            "{name}.texture_count must be from 1 to MLN_TEXTURE_RING_MAX_DEPTH"
        )));
    }
    let kinds = export_kinds(ring.export_kinds);
    if ring.export_kinds == 0 || export_flags(kinds) != ring.export_kinds {
        return Err(Error::invalid_argument(format!("{name}.export_kinds must name known kinds of image")));
    }
    let formats = if ring.dma_buf_format_count == 0 {
        &[][..]
    } else if ring.dma_buf_formats.is_null() {
        return Err(Error::invalid_argument(format!("{name}.dma_buf_formats must not be null")));
    } else {
        // SAFETY: the caller's contract.
        unsafe { core::slice::from_raw_parts(ring.dma_buf_formats, ring.dma_buf_format_count) }
    };
    if ring.export_kinds & MLN_GPU_EXPORT_KIND_FLAG_DMA_BUF != 0 && formats.is_empty() {
        return Err(Error::invalid_argument(format!("{name} needs dma_buf_formats to export dmabufs")));
    }
    let ring = ExportedRing {
        depth: ring.texture_count as usize,
        kinds,
        dma_buf_formats: formats
            .iter()
            .map(|format| DmaBufFormat { fourcc: format.fourcc, modifier: format.modifier })
            .collect(),
        android_hardware_buffer_usage: ring.android_hardware_buffer_usage,
        keep_depth: false,
    };
    Ok(Target::Exported { size, ring })
}

/// A `CAMetalLayer`'s target, on the platforms that have one.
fn metal_layer(size: Size, layer: NonNull<c_void>) -> Target {
    #[cfg(backend_metal)]
    {
        Target::Surface { size, kind: SurfaceType::MetalLayer, surface: WindowSurface::MetalLayer(layer) }
    }
    #[cfg(not(backend_metal))]
    {
        let _ = (size, layer);
        Target::Unsupported("this build has no Metal layers")
    }
}

fn unsupported(message: impl Into<std::borrow::Cow<'static, str>>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

/// `mln_map_attach_target()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_attach_target(
    map: mln_map,
    target: *const mln_render_target,
    device: mln_gpu_device,
    options: *const mln_render_attach_options,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        let map_handle = map;
        let map = map::resolve(map_handle)?;
        // SAFETY: the caller's contract.
        let target = unsafe { read_target(target, Some(map.map.scale_factor())) }?;
        let device = gpu_device::resolve(device)?;
        // SAFETY: the caller's contract.
        let options = unsafe { render_session::attach_options(options) }?;
        // SAFETY: the caller's contract.
        let pending = unsafe { PendingCompletion::new(completion) }?;
        if options.keep_depth && !matches!(target, Target::Exported { .. }) {
            return Err(unsupported("only an exported ring keeps depth for the host"));
        }
        let target = match target {
            Target::Offscreen(size) => {
                options.require_core_worker("an offscreen target renders on a core worker")?;
                RenderTarget::Offscreen { size, device }
            }
            Target::Surface { size, kind, surface } => {
                let presents =
                    device.as_ref().map_or(kind.presents_without_device(), |device| device.presents_to(kind));
                if !presents {
                    return Err(unsupported(format!("the device presents to no {kind:?} surface")));
                }
                // A layer is the host's to present to from its own thread,
                // and a window the library's.
                if kind != SurfaceType::MetalLayer {
                    options.require_core_worker("a window target renders on a core worker")?;
                }
                // SAFETY: the caller's contract.
                let surface = unsafe { surface.into_surface() }?;
                RenderTarget::Surface { size, surface, device }
            }
            Target::HostSurface { size, surface } => {
                let Some(device) = device.filter(|device| {
                    device.presents_to_host_surfaces() && surface.host_backend() == Some(device.backend())
                }) else {
                    return Err(unsupported("only a device of the surface's instance or share group presents to it"));
                };
                RenderTarget::Surface { size, surface, device: Some(device) }
            }
            Target::Borrowed { size, ring } => {
                let Some(device) = device else {
                    return Err(unsupported("a borrowed ring renders on the device of its textures"));
                };
                // SAFETY: the caller's contract.
                let ring = unsafe { ring.into_ring() };
                if !ring.takes_depth_on(&device) {
                    return Err(unsupported("the device draws no depth into textures of the ring's depth format"));
                }
                RenderTarget::Borrowed { size, ring, device, producer_sync_kinds: options.producer_sync_kinds }
            }
            Target::Exported { size, mut ring } => {
                options.require_core_worker("an exported ring renders on a library thread, which owns its images")?;
                ring.keep_depth = options.keep_depth;
                RenderTarget::Exported { size, ring, device, producer_sync_kinds: options.producer_sync_kinds }
            }
            // Either driver runs on the instance's one thread.
            #[cfg(target_family = "wasm")]
            Target::WebCanvas { size, surface } => RenderTarget::Surface { size, surface, device },
            #[cfg(backend_d3d12)]
            Target::Composition { size, composition } => {
                if device.as_ref().is_some_and(|device| device.backend() != ::mln_runtime::BackendType::D3D12) {
                    return Err(unsupported("a composition swap chain presents on a D3D12 device"));
                }
                let panel = composition.kind == crate::generated::types::MLN_D3D12_COMPOSITION_KIND_SWAP_CHAIN_PANEL;
                // SAFETY: the caller's contract.
                let surface = unsafe { composition.into_surface() }?;
                if panel {
                    options.require_caller_thread(
                        "a SwapChainPanel takes its swap chain on its UI thread, which drives the target",
                    )?;
                } else {
                    options.require_core_worker("a DirectComposition visual renders on a core worker")?;
                }
                RenderTarget::Surface { size, surface, device }
            }
            Target::Unsupported(message) => return Err(unsupported(message)),
        };
        let reply = crate::runtime::command_reply(Some(pending));
        render_session::attach(map_handle, &map, target, options, reply)
    })
}

/// `mln_map_set_target()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_set_target(
    map: mln_map,
    target: *const mln_render_target,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // A stale map has no scale factor to check the target's size with:
        // we check it once the map and target are found.
        // SAFETY: the caller's contract.
        let target = unsafe { read_target(target, None) }?;
        if let Target::Offscreen(_) = target {
            return Err(unsupported("an offscreen target replaces no window"));
        }
        // SAFETY: the caller's contract.
        let pending = unsafe { PendingCompletion::optional(completion) }?;
        let map_obj = map::resolve(map)?;
        let snapshot = map_obj
            .map
            .render_snapshot()?
            .ok_or_else(|| Error::invalid_state("the map has no attached render target"))?;
        match snapshot.state {
            RenderSessionState::Attaching | RenderSessionState::Attached => {}
            RenderSessionState::Failed => {
                return Err(snapshot.failure.map_or_else(|| Error::failed("the render target failed"), Error::from));
            }
            RenderSessionState::Detaching | RenderSessionState::Detached | RenderSessionState::Abandoned => {
                return Err(Error::invalid_state("the map has no attached render target"));
            }
        }
        let scale_factor = snapshot.extent.scale_factor;
        if let Some(size) = target.size() {
            physical_size(mln_logical_extent { width: size.width, height: size.height, scale_factor })?;
        }
        let (size, surface) = match target {
            Target::Surface { size, kind, surface } => {
                if !kind.presents_with_any() {
                    return Err(unsupported(format!("this build presents to no {kind:?} surface")));
                }
                // SAFETY: the caller's contract.
                (size, unsafe { surface.into_surface() }?)
            }
            Target::HostSurface { size, surface } => (size, surface),
            #[cfg(target_family = "wasm")]
            Target::WebCanvas { size, surface } => (size, surface),
            #[cfg(backend_d3d12)]
            Target::Composition { size, composition } => {
                // SAFETY: the caller's contract.
                (size, unsafe { composition.into_surface() }?)
            }
            Target::Borrowed { size, ring } => {
                // SAFETY: the caller's contract.
                let ring = unsafe { ring.into_ring() };
                let reply = match pending {
                    None => completion::discard_reply(),
                    Some(pending) => {
                        let map = map_obj.map.clone();
                        completion::reply(Some(pending), move |result| {
                            let applied = result.as_ref().ok().map(|(applied, _)| applied);
                            let generations = map::generations(&map, applied);
                            let value = result.map(|(_, sync)| Plain(acquired_frame::c_sync(sync)));
                            (value.map_err(Error::from), generations)
                        })
                    }
                };
                map_obj.map.set_ring(size, ring, reply)?;
                return Ok(());
            }
            Target::Exported { size, ring } => {
                map_obj.map.set_exported(size, &ring, map_obj.command_reply(pending))?;
                return Ok(());
            }
            Target::Unsupported(message) => return Err(unsupported(message)),
            Target::Offscreen(_) => return Err(unsupported("an offscreen target replaces no window")),
        };
        map_obj.map.set_surface(size, surface, map_obj.command_reply(pending))?;
        Ok(())
    })
}

#[cfg(test)]
#[path = "render_target_tests.rs"]
mod tests;
