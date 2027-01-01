//! Dynamic style image and image source GPU frame publication (`style.h`):
//! `mln_map_update_dynamic_images()`.

use core::ffi::c_void;
use std::sync::Arc;

use mln_engine::image::{DynamicImageTarget, GpuImage, ImageFrame};
use mln_gfx::gpu::{TextureFormat, TextureRegion};
use mln_style::error::ErrorKind;

use crate::callback::Registration;
use crate::error::Error;
use crate::generated::types::{
    MLN_DYNAMIC_IMAGE_TARGET_KIND_IMAGE_SOURCE, MLN_DYNAMIC_IMAGE_TARGET_KIND_STYLE_IMAGE,
    MLN_GPU_IMAGE_FRAME_KIND_ANDROID_HARDWARE_BUFFER, MLN_GPU_IMAGE_FRAME_KIND_D3D12,
    MLN_GPU_IMAGE_FRAME_KIND_IO_SURFACE, MLN_GPU_IMAGE_FRAME_KIND_METAL, MLN_GPU_IMAGE_FRAME_KIND_OPEN_GL,
    MLN_GPU_IMAGE_FRAME_KIND_TEXTURE, MLN_GPU_IMAGE_FRAME_KIND_VULKAN, MLN_GPU_IMAGE_FRAME_KIND_WEB_GL,
    MLN_GPU_IMAGE_FRAME_KIND_WEB_GPU, MLN_GPU_SYNC_CPU_COMPLETE, MLN_GPU_SYNC_D3D12_FENCE,
    MLN_GPU_SYNC_METAL_SHARED_EVENT, MLN_GPU_SYNC_OPEN_GL_FENCE, MLN_GPU_SYNC_QUEUE_ORDER, MLN_GPU_SYNC_SYNC_FD,
    MLN_GPU_SYNC_VULKAN_TIMELINE_SEMAPHORE, mln_completion, mln_diagnostic, mln_dynamic_image_region,
    mln_gpu_image_frame, mln_gpu_image_release, mln_gpu_sync, mln_map, mln_status,
};
use crate::map::command;
use crate::{abi, acquired_frame, handles, style, texture};

// MARK: - Release callback hook

/// Validated `mln_gpu_image_release` not yet owned by the library. Dropping it
/// without [`accept`](Self::accept) leaves `user_data` with the caller.
struct PendingRelease {
    callback: unsafe extern "C" fn(*mut c_void),
    registration: Registration,
}

impl PendingRelease {
    fn new(release: &mln_gpu_image_release) -> Result<Option<Self>, Error> {
        match release.callback {
            None if release.release_user_data.is_some() => {
                Err(Error::invalid_argument("a disabled release callback must not retain user data"))
            }
            None if release.queue != handles::NULL => {
                Err(Error::invalid_argument("a disabled release callback must not name a queue"))
            }
            None => Ok(None),
            Some(cb) => {
                let (callback, registration) = Registration::new(
                    "mln_gpu_image_release",
                    Some(cb),
                    release.user_data,
                    release.release_user_data,
                    release.queue,
                )?;
                Ok(Some(Self { callback, registration }))
            }
        }
    }

    fn accept(self) -> Arc<ReleaseHook> {
        self.registration.accept();
        Arc::new(ReleaseHook { callback: self.callback, registration: self.registration })
    }
}

/// Invokes the host's accepted `mln_gpu_image_release` when the last reference
/// to the published [`GpuImage`] drops.
struct ReleaseHook {
    callback: unsafe extern "C" fn(*mut c_void),
    registration: Registration,
}

impl Drop for ReleaseHook {
    fn drop(&mut self) {
        let callback = self.callback;
        self.registration.deliver(move |user_data| {
            // SAFETY: the host's release callback, called once when the
            // published texture is free.
            unsafe { callback(user_data.get()) };
        });
    }
}

// MARK: - Sync & region validation

#[cfg_attr(
    not(any(
        backend_metal,
        backend_vulkan,
        backend_d3d12,
        backend_gl,
        backend_webgl,
        target_os = "android",
        all(target_family = "wasm", feature = "webgpu")
    )),
    expect(dead_code, reason = "only used when a backend accepts GPU image frames")
)]
fn unsupported_sync() -> Error {
    Error::new(ErrorKind::Unsupported, "ready_sync kind is not supported for this frame kind")
}

/// Parses an embedded `mln_gpu_sync` (`size` is ignored per the header contract).
fn parse_sync(sync: &mln_gpu_sync) -> Result<Option<mln_gpu_sync>, Error> {
    match sync.kind {
        MLN_GPU_SYNC_CPU_COMPLETE => Ok(None),
        MLN_GPU_SYNC_QUEUE_ORDER => Ok(Some(*sync)),
        MLN_GPU_SYNC_OPEN_GL_FENCE
        | MLN_GPU_SYNC_VULKAN_TIMELINE_SEMAPHORE
        | MLN_GPU_SYNC_METAL_SHARED_EVENT
        | MLN_GPU_SYNC_D3D12_FENCE => {
            if sync.handle == 0 {
                return Err(Error::invalid_argument("mln_gpu_image_frame.ready_sync.handle must not be 0"));
            }
            Ok(Some(*sync))
        }
        MLN_GPU_SYNC_SYNC_FD => {
            if acquired_frame::sync_file_descriptor(sync.handle)?.is_none() {
                Ok(None)
            } else {
                Ok(Some(*sync))
            }
        }
        _ => Err(Error::invalid_argument("mln_gpu_image_frame.ready_sync.kind is invalid")),
    }
}

/// Duplicates a caller-owned sync file descriptor so the caller keeps its fd.
#[cfg(any(all(backend_vulkan, unix), target_os = "android"))]
fn dup_sync_fd(handle: u64) -> Result<Option<std::os::fd::OwnedFd>, Error> {
    use std::os::fd::BorrowedFd;
    let Some(raw) = acquired_frame::sync_file_descriptor(handle)? else {
        return Ok(None);
    };
    // SAFETY: caller's contract on the live sync file descriptor; duplicating
    // leaves the caller's descriptor untouched.
    let fd = unsafe { BorrowedFd::borrow_raw(raw) }
        .try_clone_to_owned()
        .map_err(|e| Error::invalid_argument(format!("ready_sync.handle is not a valid sync file descriptor: {e}")))?;
    Ok(Some(fd))
}

/// Validates `regions` against a texture of `size`.
///
/// # Safety
/// `regions` points to `region_count` readable entries with valid `id` views
/// when `region_count` is nonzero.
unsafe fn parse_regions(
    regions: *const mln_dynamic_image_region,
    region_count: usize,
    size: mln_gfx::Size,
) -> Result<Vec<(DynamicImageTarget, TextureRegion)>, Error> {
    if region_count == 0 {
        return Err(Error::invalid_argument("regions must not be empty"));
    }
    if regions.is_null() {
        return Err(Error::invalid_argument("regions must not be null when region_count is nonzero"));
    }
    // SAFETY: caller's contract.
    let regions = unsafe { core::slice::from_raw_parts(regions, region_count) };
    let mut placed = Vec::with_capacity(regions.len());
    for region in regions {
        // SAFETY: caller's contract on each region's `id`.
        let id = unsafe { style::required_text(region.id, "id") }?;
        let rect = TextureRegion { x: region.x, y: region.y, size: mln_gfx::Size::new(region.width, region.height) };
        rect.bytes_per_row(size, TextureFormat::Rgba8Unorm).map_err(|e| Error::invalid_argument(e.to_string()))?;
        let target = match region.kind {
            MLN_DYNAMIC_IMAGE_TARGET_KIND_STYLE_IMAGE => DynamicImageTarget::StyleImage(id),
            MLN_DYNAMIC_IMAGE_TARGET_KIND_IMAGE_SOURCE => DynamicImageTarget::ImageSource(id),
            _ => return Err(Error::invalid_argument("mln_dynamic_image_region.kind is invalid")),
        };
        placed.push((target, rect));
    }
    Ok(placed)
}

// MARK: - Per-backend GpuImage builders

#[cfg(backend_metal)]
type MetalReadyEvent = (*const objc2::runtime::ProtocolObject<dyn mln_mtl::objc2_metal::MTLEvent>, u64);

#[cfg(backend_metal)]
fn parse_metal_ready(ready: Option<mln_gpu_sync>) -> Result<Option<MetalReadyEvent>, Error> {
    match ready {
        None => Ok(None),
        Some(s) if s.kind == MLN_GPU_SYNC_QUEUE_ORDER => Ok(None),
        Some(s) if s.kind == MLN_GPU_SYNC_METAL_SHARED_EVENT => {
            let ptr = s.handle as usize as *const objc2::runtime::ProtocolObject<dyn mln_mtl::objc2_metal::MTLEvent>;
            if ptr.is_null() {
                return Err(Error::invalid_argument("ready_sync.handle must not be null"));
            }
            Ok(Some((ptr, s.value)))
        }
        Some(_) => Err(unsupported_sync()),
    }
}

#[cfg(backend_metal)]
unsafe fn build_metal_texture(
    texture_ptr: *const objc2::runtime::ProtocolObject<dyn mln_mtl::objc2_metal::MTLTexture>,
    ready: Option<mln_gpu_sync>,
) -> Result<(GpuImage, mln_gfx::Size), Error> {
    use mln_mtl::objc2_metal::MTLTexture as _;

    // SAFETY: caller's contract on the Metal texture.
    let texture = unsafe { texture_ptr.as_ref() }.ok_or_else(|| Error::invalid_argument("missing Metal texture"))?;
    let size = mln_gfx::Size::new(texture.width() as u32, texture.height() as u32);
    let ready_event = parse_metal_ready(ready)?;
    let mut image = mln_mtl::MetalImage::new(texture).map_err(crate::error::from_gfx)?;
    if let Some((event_ptr, value)) = ready_event {
        // SAFETY: caller's contract on `ready_sync.handle` (`MTLSharedEvent` / `MTLEvent`).
        let event = unsafe { &*event_ptr };
        image.wait_for(event, value);
    }
    Ok((GpuImage::new(image), size))
}

#[cfg(backend_metal)]
unsafe fn build_io_surface(
    surface_ptr: *const c_void,
    ready: Option<mln_gpu_sync>,
) -> Result<(GpuImage, mln_gfx::Size), Error> {
    use mln_mtl::objc2_io_surface::IOSurfaceRef;

    // SAFETY: caller's contract on `IOSurfaceRef`.
    let surface = unsafe { surface_ptr.cast::<IOSurfaceRef>().as_ref() }
        .ok_or_else(|| Error::invalid_argument("missing IOSurface"))?;
    let ready_event = parse_metal_ready(ready)?;
    let mut image = mln_mtl::IoSurfaceImage::new(surface).map_err(crate::error::from_gfx)?;
    if let Some((event_ptr, value)) = ready_event {
        // SAFETY: caller's contract on `ready_sync.handle` (`MTLSharedEvent` / `MTLEvent`).
        let event = unsafe { &*event_ptr };
        image.wait_for(event, value);
    }
    let size = image.size();
    Ok((GpuImage::new(image), size))
}

#[cfg(backend_vulkan)]
fn parse_vulkan_ready(ready: Option<mln_gpu_sync>) -> Result<Option<mln_vulkan::VulkanReady>, Error> {
    use mln_vulkan::ash::vk::{self, Handle as _};

    match ready {
        None => Ok(None),
        Some(s) if s.kind == MLN_GPU_SYNC_QUEUE_ORDER => Ok(None),
        Some(s) if s.kind == MLN_GPU_SYNC_VULKAN_TIMELINE_SEMAPHORE => {
            Ok(Some(mln_vulkan::VulkanReady::TimelineSemaphore {
                semaphore: vk::Semaphore::from_raw(s.handle),
                value: s.value,
            }))
        }
        #[cfg(unix)]
        Some(s) if s.kind == MLN_GPU_SYNC_SYNC_FD => Ok(dup_sync_fd(s.handle)?.map(mln_vulkan::VulkanReady::SyncFd)),
        Some(_) => Err(unsupported_sync()),
    }
}

#[cfg(backend_d3d12)]
use mln_d3d12::windows::Win32::Foundation::HANDLE as D3d12Handle;
#[cfg(backend_d3d12)]
use mln_d3d12::windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATES, ID3D12Device, ID3D12Fence,
    ID3D12Resource,
};
#[cfg(backend_d3d12)]
use mln_d3d12::windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

#[cfg(backend_d3d12)]
unsafe fn open_d3d12_ready(
    device: &ID3D12Device,
    ready: Option<mln_gpu_sync>,
) -> Result<Option<(ID3D12Fence, u64)>, Error> {
    match ready {
        None => Ok(None),
        Some(s) if s.kind == MLN_GPU_SYNC_QUEUE_ORDER => Ok(None),
        Some(s) if s.kind == MLN_GPU_SYNC_D3D12_FENCE => {
            let mut fence: Option<ID3D12Fence> = None;
            // SAFETY: caller's contract on the shared NT handle to an `ID3D12Fence`.
            unsafe { device.OpenSharedHandle(D3d12Handle(s.handle as usize as *mut c_void), &raw mut fence) }.map_err(
                |e| Error::invalid_argument(format!("ready_sync could not open D3D12 shared fence handle: {e}")),
            )?;
            let fence = fence.ok_or_else(|| Error::invalid_argument("ready_sync did not resolve to an ID3D12Fence"))?;
            Ok(Some((fence, s.value)))
        }
        Some(_) => Err(unsupported_sync()),
    }
}

#[cfg(backend_gl)]
fn parse_gl_ready(ready: Option<mln_gpu_sync>) -> Result<Option<mln_gl::glow::NativeFence>, Error> {
    match ready {
        None => Ok(None),
        Some(s) if s.kind == MLN_GPU_SYNC_QUEUE_ORDER => Ok(None),
        Some(s) if s.kind == MLN_GPU_SYNC_OPEN_GL_FENCE => {
            Ok(Some(mln_gl::glow::NativeFence((s.handle as usize as *mut c_void).cast())))
        }
        Some(_) => Err(unsupported_sync()),
    }
}

#[cfg(any(backend_webgl, all(target_family = "wasm", feature = "webgpu")))]
fn check_queue_order_only(ready: Option<mln_gpu_sync>) -> Result<(), Error> {
    if ready.is_some_and(|s| s.kind != MLN_GPU_SYNC_QUEUE_ORDER) {
        return Err(unsupported_sync());
    }
    Ok(())
}

#[cfg(target_os = "android")]
mod ahb {
    use core::ffi::c_void;
    use core::ptr::NonNull;
    use std::sync::OnceLock;

    use crate::error::Error;

    /// `AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM`.
    const FORMAT_R8G8B8A8_UNORM: u32 = 1;

    #[repr(C)]
    #[derive(Default)]
    struct Desc {
        width: u32,
        height: u32,
        layers: u32,
        format: u32,
        usage: u64,
        stride: u32,
        rfu0: u32,
        rfu1: u64,
    }

    type Acquire = unsafe extern "C" fn(*mut c_void);
    type Release = unsafe extern "C" fn(*mut c_void);
    type Describe = unsafe extern "C" fn(*const c_void, *mut Desc);

    struct Functions {
        acquire: Acquire,
        release: Release,
        describe: Describe,
    }

    fn functions() -> Option<&'static Functions> {
        static FUNCTIONS: OnceLock<Option<Functions>> = OnceLock::new();
        FUNCTIONS
            .get_or_init(|| {
                // SAFETY: libnativewindow is a system library on Android API 26+.
                unsafe {
                    let lib = libc::dlopen(c"libnativewindow.so".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                    if lib.is_null() {
                        return None;
                    }
                    let acquire = libc::dlsym(lib, c"AHardwareBuffer_acquire".as_ptr());
                    let release = libc::dlsym(lib, c"AHardwareBuffer_release".as_ptr());
                    let describe = libc::dlsym(lib, c"AHardwareBuffer_describe".as_ptr());
                    if acquire.is_null() || release.is_null() || describe.is_null() {
                        return None;
                    }
                    Some(Functions {
                        acquire: core::mem::transmute::<*mut c_void, Acquire>(acquire),
                        release: core::mem::transmute::<*mut c_void, Release>(release),
                        describe: core::mem::transmute::<*mut c_void, Describe>(describe),
                    })
                }
            })
            .as_ref()
    }

    /// RAII guard holding one `AHardwareBuffer_acquire` reference.
    pub(super) struct Guard {
        buffer: NonNull<c_void>,
        release: Release,
    }

    // SAFETY: `AHardwareBuffer_release` may be called on any thread.
    unsafe impl Send for Guard {}
    // SAFETY: `Guard` never mutates through the pointer.
    unsafe impl Sync for Guard {}

    impl Drop for Guard {
        fn drop(&mut self) {
            // SAFETY: `acquire` retained this reference.
            unsafe { (self.release)(self.buffer.as_ptr()) };
        }
    }

    /// Validates an `AHardwareBuffer*`, acquires a reference to it, and returns
    /// `(size, guard)`.
    ///
    /// # Safety
    /// `buffer` is a live `AHardwareBuffer*`.
    pub(super) unsafe fn acquire(buffer: NonNull<c_void>) -> Result<(mln_gfx::Size, Guard), Error> {
        let fns = functions().ok_or_else(|| {
            Error::new(mln_style::error::ErrorKind::Unsupported, "Android hardware buffers need API level 26 or later")
        })?;
        let mut desc = Desc::default();
        // SAFETY: `buffer` is a live `AHardwareBuffer*` by caller's contract.
        unsafe { (fns.describe)(buffer.as_ptr(), &raw mut desc) };
        if desc.format != FORMAT_R8G8B8A8_UNORM {
            return Err(Error::invalid_argument("expected an AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM AHardwareBuffer"));
        }
        let size = mln_gfx::Size::new(desc.width, desc.height);
        if size.is_empty() {
            return Err(Error::invalid_argument("AHardwareBuffer dimensions must be positive"));
        }
        // SAFETY: as above.
        unsafe { (fns.acquire)(buffer.as_ptr()) };
        Ok((size, Guard { buffer, release: fns.release }))
    }
}

/// Validates the frame and constructs a [`GpuImage`] with its dimensions.
///
/// # Safety
/// Native handles inside `frame` follow the header's contract.
unsafe fn build_gpu_image(
    frame: &mln_gpu_image_frame,
    ready: Option<mln_gpu_sync>,
) -> Result<(GpuImage, mln_gfx::Size), Error> {
    match frame.kind {
        MLN_GPU_IMAGE_FRAME_KIND_TEXTURE => {
            // SAFETY: `frame.kind == MLN_GPU_IMAGE_FRAME_KIND_TEXTURE`.
            let handle = unsafe { frame.data.texture.texture };
            let obj = texture::resolve(handle)?;
            match &obj.inner {
                #[cfg(backend_metal)]
                texture::GpuTextureInner::Metal { image, .. } => {
                    let texture_ptr = core::ptr::from_ref(image.texture());
                    // SAFETY: `obj` keeps the Metal texture (and any IOSurface) alive.
                    let (source, size) = unsafe { build_metal_texture(texture_ptr, ready) }?;
                    Ok((source.with_owner(obj), size))
                }
                #[cfg(backend_vulkan)]
                texture::GpuTextureInner::Vulkan(allocated) => {
                    use mln_vulkan::ash::vk;
                    let ready = parse_vulkan_ready(ready)?;
                    Ok((allocated.as_frame(vk::ImageLayout::GENERAL, ready), allocated.size()))
                }
                #[cfg(backend_d3d12)]
                texture::GpuTextureInner::D3d12(allocated) => {
                    // SAFETY: `allocated.device()` is live and `ready` follows the header contract.
                    let ready = unsafe { open_d3d12_ready(allocated.device().device(), ready) }?;
                    Ok((allocated.as_frame(D3D12_RESOURCE_STATE_COMMON, ready), allocated.size()))
                }
                #[cfg(backend_gl)]
                texture::GpuTextureInner::Gl(allocated) => {
                    let ready = parse_gl_ready(ready)?;
                    // SAFETY: `allocated` keeps the texture alive and `ready` follows the header contract.
                    Ok((unsafe { allocated.as_frame(ready) }, allocated.size()))
                }
                #[cfg(backend_webgl)]
                texture::GpuTextureInner::WebGl { texture, .. } => {
                    check_queue_order_only(ready)?;
                    Ok((texture.as_frame(), texture.size()))
                }
                #[cfg(all(target_family = "wasm", feature = "webgpu"))]
                texture::GpuTextureInner::WebGpu { device, image, .. } => {
                    check_queue_order_only(ready)?;
                    let frame_img =
                        mln_webgpu::WebGpuImage::new(device, &image.texture()).map_err(crate::error::from_gfx)?;
                    let size = image.size();
                    Ok((GpuImage::new(frame_img).with_owner(obj), size))
                }
                #[cfg(not(any(
                    backend_metal,
                    backend_vulkan,
                    backend_d3d12,
                    backend_gl,
                    backend_webgl,
                    all(target_family = "wasm", feature = "webgpu")
                )))]
                _ => {
                    let _ = ready;
                    Err(Error::new(ErrorKind::Unsupported, "GPU textures are not supported for the enabled backends"))
                }
            }
        }
        MLN_GPU_IMAGE_FRAME_KIND_METAL => {
            #[cfg(backend_metal)]
            {
                use mln_mtl::objc2::runtime::ProtocolObject;
                use mln_mtl::objc2_metal::MTLTexture;

                // SAFETY: `frame.kind == MLN_GPU_IMAGE_FRAME_KIND_METAL`.
                let metal = unsafe { frame.data.metal };
                // SAFETY: caller's contract on the Metal texture and event.
                unsafe { build_metal_texture(metal.texture.cast::<ProtocolObject<dyn MTLTexture>>(), ready) }
            }
            #[cfg(not(backend_metal))]
            {
                let _ = ready;
                Err(Error::unsupported("Metal dynamic images"))
            }
        }
        MLN_GPU_IMAGE_FRAME_KIND_VULKAN => {
            #[cfg(backend_vulkan)]
            {
                use mln_vulkan::ash::vk::{self, Handle as _};

                // SAFETY: `frame.kind == MLN_GPU_IMAGE_FRAME_KIND_VULKAN`.
                let vulkan = unsafe { frame.data.vulkan };
                let device = crate::gpu_device::get(vulkan.device)?;
                let ::mln_runtime::Device::Vulkan(vk_device) = device else {
                    return Err(Error::invalid_argument(
                        "mln_vulkan_image_frame.device must be a Vulkan mln_gpu_device",
                    ));
                };
                if vulkan.image == 0 {
                    return Err(Error::invalid_argument("mln_vulkan_image_frame.image must not be 0"));
                }
                let size = mln_gfx::Size::new(vulkan.width, vulkan.height);
                if size.is_empty() {
                    return Err(Error::invalid_argument("mln_vulkan_image_frame dimensions must be positive"));
                }
                let layout = vk::ImageLayout::from_raw(vulkan.layout as i32);
                if layout == vk::ImageLayout::UNDEFINED {
                    return Err(Error::invalid_argument(
                        "mln_vulkan_image_frame.layout must not be VK_IMAGE_LAYOUT_UNDEFINED",
                    ));
                }
                let ready = parse_vulkan_ready(ready)?;
                // SAFETY: caller's contract on the Vulkan image handle and sync object.
                let mut image = unsafe {
                    mln_vulkan::VulkanImage::new(&vk_device, vk::Image::from_raw(vulkan.image), size, Arc::new(()))
                }
                .with_layout(layout);
                match ready {
                    None => {}
                    Some(mln_vulkan::VulkanReady::TimelineSemaphore { semaphore, value }) => {
                        // SAFETY: caller keeps the timeline semaphore alive until `on_release`.
                        unsafe { image.wait_timeline_semaphore(semaphore, value) };
                    }
                    #[cfg(unix)]
                    Some(mln_vulkan::VulkanReady::SyncFd(fd)) => image.wait_sync_fd(fd),
                }
                Ok((GpuImage::new(image), size))
            }
            #[cfg(not(backend_vulkan))]
            {
                let _ = ready;
                Err(Error::unsupported("Vulkan dynamic images"))
            }
        }
        MLN_GPU_IMAGE_FRAME_KIND_D3D12 => {
            #[cfg(backend_d3d12)]
            {
                use mln_d3d12::windows::core::{IUnknown, Interface as _};

                // SAFETY: `frame.kind == MLN_GPU_IMAGE_FRAME_KIND_D3D12`.
                let d3d12 = unsafe { frame.data.d3d12 };
                if d3d12.resource.is_null() {
                    return Err(Error::invalid_argument("mln_d3d12_image_frame.resource must not be null"));
                }
                // SAFETY: caller's contract on the live `ID3D12Resource`.
                let resource = unsafe { IUnknown::from_raw_borrowed(&d3d12.resource) }
                    .and_then(|u| u.cast::<ID3D12Resource>().ok())
                    .ok_or_else(|| Error::invalid_argument("mln_d3d12_image_frame.resource is no ID3D12Resource"))?;
                // SAFETY: `resource` is a valid retained `ID3D12Resource`.
                let desc = unsafe { resource.GetDesc() };
                if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
                    || desc.Format != DXGI_FORMAT_R8G8B8A8_UNORM
                    || desc.SampleDesc.Count != 1
                {
                    return Err(Error::invalid_argument(
                        "expected a single-sample 2D DXGI_FORMAT_R8G8B8A8_UNORM ID3D12Resource",
                    ));
                }
                let width = u32::try_from(desc.Width)
                    .map_err(|_| Error::invalid_argument("D3D12 resource width overflows u32"))?;
                let size = mln_gfx::Size::new(width, desc.Height);
                if size.is_empty() {
                    return Err(Error::invalid_argument("D3D12 resource dimensions must be positive"));
                }
                let ready_fence = if ready.is_some_and(|s| s.kind == MLN_GPU_SYNC_D3D12_FENCE) {
                    let mut dev: Option<ID3D12Device> = None;
                    // SAFETY: `resource` is valid.
                    unsafe { resource.GetDevice(&raw mut dev) }
                        .map_err(|e| Error::failed(format!("reading ID3D12Device from resource failed: {e}")))?;
                    let dev = dev.ok_or_else(|| Error::failed("ID3D12Resource returned no ID3D12Device"))?;
                    // SAFETY: caller's contract on `ready_sync.handle`.
                    unsafe { open_d3d12_ready(&dev, ready) }?
                } else {
                    if ready.is_some_and(|s| s.kind != MLN_GPU_SYNC_QUEUE_ORDER) {
                        return Err(unsupported_sync());
                    }
                    None
                };
                // SAFETY: validated single-sample 2D RGBA8 resource.
                let mut image = unsafe { mln_d3d12::D3d12Image::new(resource) }
                    .with_state(D3D12_RESOURCE_STATES(d3d12.state as i32));
                if let Some((fence, value)) = ready_fence {
                    image.wait_for(fence, value);
                }
                Ok((GpuImage::new(image), size))
            }
            #[cfg(not(backend_d3d12))]
            {
                let _ = ready;
                Err(Error::unsupported("D3D12 dynamic images"))
            }
        }
        MLN_GPU_IMAGE_FRAME_KIND_OPEN_GL => {
            #[cfg(backend_gl)]
            {
                // SAFETY: `frame.kind == MLN_GPU_IMAGE_FRAME_KIND_OPEN_GL`.
                let gl = unsafe { frame.data.open_gl };
                let tex_name = std::num::NonZeroU32::new(gl.texture)
                    .ok_or_else(|| Error::invalid_argument("mln_open_gl_image_frame.texture must not be 0"))?;
                let size = mln_gfx::Size::new(gl.width, gl.height);
                if size.is_empty() {
                    return Err(Error::invalid_argument("mln_open_gl_image_frame dimensions must be positive"));
                }
                let ready_fence = parse_gl_ready(ready)?;
                // SAFETY: caller's contract on the OpenGL texture name and optional fence.
                let mut image = unsafe { mln_gl::GlImage::new(tex_name, size) };
                if let Some(fence) = ready_fence {
                    // SAFETY: caller keeps `GLsync` alive until `on_release`.
                    unsafe { image.wait_fence(fence) };
                }
                Ok((GpuImage::new(image), size))
            }
            #[cfg(not(backend_gl))]
            {
                let _ = ready;
                Err(Error::unsupported("OpenGL dynamic images"))
            }
        }
        MLN_GPU_IMAGE_FRAME_KIND_WEB_GL => {
            #[cfg(backend_webgl)]
            {
                use wasm_bindgen::JsCast as _;

                check_queue_order_only(ready)?;
                // SAFETY: `frame.kind == MLN_GPU_IMAGE_FRAME_KIND_WEB_GL`.
                let web_gl = unsafe { frame.data.web_gl };
                let size = mln_gfx::Size::new(web_gl.width, web_gl.height);
                if size.is_empty() {
                    return Err(Error::invalid_argument("WebGL texture dimensions must be positive"));
                }
                let texture = crate::web::required(web_gl.texture, "texture")?
                    .dyn_into::<web_sys::WebGlTexture>()
                    .map_err(|_| Error::invalid_argument("expected a WebGLTexture"))?;
                Ok((GpuImage::new(mln_gl::GlImage::new(mln_gl::WebTexture::new(texture), size)), size))
            }
            #[cfg(not(backend_webgl))]
            {
                let _ = ready;
                Err(Error::unsupported("WebGL dynamic images"))
            }
        }
        MLN_GPU_IMAGE_FRAME_KIND_WEB_GPU => {
            #[cfg(all(target_family = "wasm", feature = "webgpu"))]
            {
                check_queue_order_only(ready)?;
                // SAFETY: `frame.kind == MLN_GPU_IMAGE_FRAME_KIND_WEB_GPU`.
                let web_gpu = unsafe { frame.data.web_gpu };
                let device = crate::gpu_device::get(web_gpu.device)?;
                let ::mln_runtime::Device::WebGpu(dev) = device else {
                    return Err(Error::invalid_argument(
                        "mln_web_gpu_image_frame.device must be a WebGPU mln_gpu_device",
                    ));
                };
                let texture = crate::web::required(web_gpu.texture, "texture")?;
                let image = mln_webgpu::WebGpuImage::new(&dev, &texture).map_err(crate::error::from_gfx)?;
                let size = image.size();
                Ok((GpuImage::new(image), size))
            }
            #[cfg(not(all(target_family = "wasm", feature = "webgpu")))]
            {
                let _ = ready;
                Err(Error::unsupported("WebGPU dynamic images"))
            }
        }
        MLN_GPU_IMAGE_FRAME_KIND_ANDROID_HARDWARE_BUFFER => {
            #[cfg(target_os = "android")]
            {
                use core::ptr::NonNull;

                let sync_fd = match ready {
                    None => None,
                    Some(s) if s.kind == MLN_GPU_SYNC_SYNC_FD => dup_sync_fd(s.handle)?,
                    Some(_) => return Err(unsupported_sync()),
                };
                // SAFETY: `frame.kind == MLN_GPU_IMAGE_FRAME_KIND_ANDROID_HARDWARE_BUFFER`.
                let buffer_ptr = unsafe { frame.data.android_hardware_buffer.buffer };
                let buffer =
                    NonNull::new(buffer_ptr).ok_or_else(|| Error::invalid_argument("missing AHardwareBuffer"))?;
                // SAFETY: caller's contract on the live `AHardwareBuffer*`.
                let (size, guard) = unsafe { ahb::acquire(buffer) }?;
                // SAFETY: `guard` retains the validated RGBA8888 buffer through drop.
                let mut image =
                    unsafe { mln_gfx::gpu::AndroidHardwareBufferImage::new(buffer.as_ptr() as usize, size) };
                if let Some(fd) = sync_fd {
                    image = image.with_sync_fd(fd);
                }
                Ok((GpuImage::new(image).with_owner(Arc::new(guard)), size))
            }
            #[cfg(not(target_os = "android"))]
            {
                let _ = ready;
                Err(Error::unsupported("Android hardware buffer dynamic images"))
            }
        }
        MLN_GPU_IMAGE_FRAME_KIND_IO_SURFACE => {
            #[cfg(backend_metal)]
            {
                // SAFETY: `frame.kind == MLN_GPU_IMAGE_FRAME_KIND_IO_SURFACE`.
                let io = unsafe { frame.data.io_surface };
                // SAFETY: caller's contract on the `IOSurfaceRef`.
                unsafe { build_io_surface(io.surface, ready) }
            }
            #[cfg(not(backend_metal))]
            {
                let _ = ready;
                Err(Error::unsupported("IOSurface dynamic images"))
            }
        }
        _ => Err(Error::invalid_argument("unknown mln_gpu_image_frame.kind")),
    }
}

// MARK: - C export

/// `mln_map_update_dynamic_images()`.
///
/// # Safety
///
/// All views, regions, and native handles follow the contract of
/// `mln_map_update_dynamic_images`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_update_dynamic_images(
    map: mln_map,
    frame: *const mln_gpu_image_frame,
    regions: *const mln_dynamic_image_region,
    region_count: usize,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: caller's contract on `frame`.
        let f = unsafe { abi::read_sized(frame) }?;
        let ready = parse_sync(&f.ready_sync)?;
        let pending_release = PendingRelease::new(&f.on_release)?;
        // SAFETY: caller's contract on native handles in `f`.
        let (source, size) = unsafe { build_gpu_image(&f, ready) }?;
        // SAFETY: caller's contract on `regions`.
        let placed = unsafe { parse_regions(regions, region_count, size) }?;
        // SAFETY: caller's contract on `completion`.
        unsafe {
            command(map, completion, |map, reply| {
                map.update_dynamic_frames_with(reply, move || {
                    let source = match pending_release {
                        Some(pending) => source.with_owner(pending.accept()),
                        None => source,
                    };
                    placed
                        .into_iter()
                        .map(|(target, region)| (target, ImageFrame::texture(source.clone(), region)))
                        .collect()
                })
            })
        }
    })
}

#[cfg(test)]
#[cfg(any(backend_metal, backend_vulkan, backend_gl))]
mod tests {
    use super::*;
    use crate::base::tests::dispose;
    use crate::generated::types::{
        MLN_FRAME_DEMAND_FORCE, MLN_GPU_DEVICE_OPTION_BACKEND, MLN_RENDER_RESULT_RENDERED, MLN_STATUS_OK,
        mln_gpu_device, mln_gpu_device_options, mln_gpu_image_frame_data, mln_gpu_texture, mln_gpu_texture_image_frame,
        mln_gpu_texture_info,
    };
    #[cfg(backend_metal)]
    use crate::generated::types::{
        MLN_GPU_TEXTURE_EXPORT_KIND_IO_SURFACE, MLN_GPU_TEXTURE_KIND_IO_SURFACE, MLN_GPU_TEXTURE_KIND_METAL,
        MLN_GPU_TEXTURE_OPTION_EXPORT, MLN_RENDER_BACKEND_METAL, MLN_STATUS_INVALID_ARGUMENT, MLN_STATUS_NOT_FOUND,
        MLN_STATUS_UNSUPPORTED, mln_gpu_texture_export, mln_gpu_texture_options, mln_metal_image_frame,
        mln_render_abandon_result,
    };
    #[cfg(backend_gl)]
    use crate::generated::types::{MLN_GPU_TEXTURE_KIND_OPEN_GL, MLN_RENDER_BACKEND_OPEN_GL};
    #[cfg(backend_vulkan)]
    use crate::generated::types::{MLN_GPU_TEXTURE_KIND_VULKAN, MLN_RENDER_BACKEND_VULKAN};
    use crate::gpu_device::mln_gpu_device_create;
    use crate::handles::NULL as MLN_HANDLE_NULL;
    use crate::map::mln_map_set_style;
    use crate::map::tests::{create_map, options, release_map, style_text, view};
    #[cfg(backend_metal)]
    use crate::render_session::mln_map_abandon_target;
    #[cfg(all(backend_metal, feature = "layer-raster"))]
    use crate::render_session::tests::read_pixel;
    use crate::render_session::tests::{
        attach_options, demand, detach_target, offscreen_target, sized, wait_for_result,
    };
    use crate::render_target::mln_map_attach_target;
    use crate::runtime::tests::{Waiter, create, release};
    use crate::style::mln_map_set_dynamic_style_image;
    use crate::texture::{mln_gpu_texture_create, mln_gpu_texture_get_info};

    const NO_DIAGNOSTIC: *mut mln_diagnostic = core::ptr::null_mut();
    const NO_SYNC: mln_gpu_sync = mln_gpu_sync { size: 0, kind: 0, handle: 0, value: 0 };
    #[cfg(all(backend_metal, feature = "layer-raster"))]
    const NO_RELEASE: mln_gpu_image_release = mln_gpu_image_release {
        callback: None,
        user_data: core::ptr::null_mut(),
        release_user_data: None,
        queue: MLN_HANDLE_NULL,
    };

    /// Tracks `on_release` callback (`<tag>c`) and `release_user_data` (`<tag>r`)
    /// invocations with a condvar so tests wait deterministically on events.
    struct ReleaseTracker {
        events: parking_lot::Mutex<String>,
        changed: parking_lot::Condvar,
    }

    impl ReleaseTracker {
        fn new() -> Arc<Self> {
            Arc::new(Self { events: parking_lot::Mutex::new(String::new()), changed: parking_lot::Condvar::new() })
        }

        fn registration(self: &Arc<Self>, tag: char) -> mln_gpu_image_release {
            let entry = Box::into_raw(Box::new((Arc::clone(self), tag))).cast::<c_void>();
            mln_gpu_image_release {
                callback: Some(Self::on_callback),
                user_data: entry,
                release_user_data: Some(Self::on_release_data),
                queue: MLN_HANDLE_NULL,
            }
        }

        unsafe extern "C" fn on_callback(user_data: *mut c_void) {
            // SAFETY: `user_data` is the boxed `(Arc<ReleaseTracker>, char)` kept alive until `on_release_data`.
            let (tracker, tag) = unsafe { &*user_data.cast::<(Arc<Self>, char)>() };
            let mut events = tracker.events.lock();
            events.push(*tag);
            events.push('c');
            tracker.changed.notify_all();
        }

        unsafe extern "C" fn on_release_data(user_data: *mut c_void) {
            // SAFETY: `on_release_data` runs once after the last callback.
            let (tracker, tag) = *unsafe { Box::from_raw(user_data.cast::<(Arc<Self>, char)>()) };
            let mut events = tracker.events.lock();
            events.push(tag);
            events.push('r');
            tracker.changed.notify_all();
        }

        #[cfg(backend_metal)]
        fn snapshot(&self) -> String {
            self.events.lock().clone()
        }

        fn wait_for(&self, expected: &str) {
            let mut events = self.events.lock();
            while events.as_str() != expected {
                self.changed.wait(&mut events);
            }
        }

        #[cfg(backend_metal)]
        fn take(&self) -> String {
            core::mem::take(&mut *self.events.lock())
        }
    }

    fn region(kind: u32, id: &str, x: u32, width: u32, height: u32) -> mln_dynamic_image_region {
        mln_dynamic_image_region { kind, id: view(id), x, y: 0, width, height }
    }

    fn create_device(backend: u32) -> Option<mln_gpu_device> {
        let mut opts = sized::<mln_gpu_device_options>();
        opts.fields = MLN_GPU_DEVICE_OPTION_BACKEND;
        opts.backend = backend;
        let mut device: mln_gpu_device = MLN_HANDLE_NULL;
        // SAFETY: local arguments.
        let status = unsafe { mln_gpu_device_create(&raw const opts, &raw mut device, NO_DIAGNOSTIC) };
        (status == MLN_STATUS_OK).then_some(device)
    }

    fn create_texture(device: mln_gpu_device, width: u32, height: u32) -> mln_gpu_texture {
        let mut tex: mln_gpu_texture = MLN_HANDLE_NULL;
        // SAFETY: local arguments.
        assert_eq!(
            unsafe { mln_gpu_texture_create(device, width, height, core::ptr::null(), &raw mut tex, NO_DIAGNOSTIC) },
            MLN_STATUS_OK
        );
        tex
    }

    fn texture_info(tex: mln_gpu_texture, kind: u32) -> Result<mln_gpu_texture_info, mln_status> {
        let mut info = sized::<mln_gpu_texture_info>();
        // SAFETY: local output.
        let status = unsafe { mln_gpu_texture_get_info(tex, kind, &raw mut info, NO_DIAGNOSTIC) };
        if status == MLN_STATUS_OK { Ok(info) } else { Err(status) }
    }

    fn texture_frame(texture: mln_gpu_texture, on_release: mln_gpu_image_release) -> mln_gpu_image_frame {
        mln_gpu_image_frame {
            size: size_of::<mln_gpu_image_frame>() as u32,
            kind: MLN_GPU_IMAGE_FRAME_KIND_TEXTURE,
            data: mln_gpu_image_frame_data { texture: mln_gpu_texture_image_frame { texture } },
            ready_sync: NO_SYNC,
            on_release,
        }
    }

    fn publish_frame(map: mln_map, frame: &mln_gpu_image_frame, regions: &[mln_dynamic_image_region]) -> mln_status {
        let published = Waiter::new();
        // SAFETY: local arguments; caller keeps native handles alive for the call.
        let status = unsafe {
            mln_map_update_dynamic_images(
                map,
                frame,
                regions.as_ptr(),
                regions.len(),
                &raw const published.descriptor,
                NO_DIAGNOSTIC,
            )
        };
        if status != MLN_STATUS_OK {
            published.unused();
            return status;
        }
        published.status()
    }

    fn map_with_images_and_source(runtime: crate::generated::types::mln_runtime, side: u32) -> mln_map {
        let map = create_map(runtime, &options(1.0));
        let styled = Waiter::new();
        let style = style_text(
            r#"{
                "version": 8,
                "sources": {
                    "overlay": {
                        "type": "image",
                        "coordinates": [[-180, 85], [180, 85], [180, -85], [-180, -85]]
                    }
                },
                "layers": [
                    {"id": "overlay", "type": "raster", "source": "overlay", "paint": {"raster-fade-duration": 0}}
                ]
            }"#,
        );
        // SAFETY: local arguments.
        unsafe { mln_map_set_style(map, &raw const style, &raw const styled.descriptor, NO_DIAGNOSTIC) };
        assert_eq!(styled.status(), MLN_STATUS_OK);
        for id in ["left", "right"] {
            let registered = Waiter::new();
            // SAFETY: local arguments.
            unsafe {
                mln_map_set_dynamic_style_image(
                    map,
                    view(id),
                    side,
                    side,
                    core::ptr::null(),
                    &raw const registered.descriptor,
                    NO_DIAGNOSTIC,
                )
            };
            assert_eq!(registered.status(), MLN_STATUS_OK);
        }
        map
    }

    fn attach_offscreen(map: mln_map, device: mln_gpu_device, width: u32, height: u32) {
        let target = offscreen_target(width, height);
        let attached = Waiter::new();
        let attach = attach_options();
        // SAFETY: local arguments.
        let status = unsafe {
            mln_map_attach_target(
                map,
                &raw const target,
                device,
                &raw const attach,
                &raw const attached.descriptor,
                NO_DIAGNOSTIC,
            )
        };
        assert_eq!((status, attached.status()), (MLN_STATUS_OK, MLN_STATUS_OK));
    }

    #[cfg(any(backend_vulkan, backend_gl))]
    fn publish_render_and_release_texture(device: mln_gpu_device, tex: mln_gpu_texture, tag: char) {
        let runtime = create();
        let map = map_with_images_and_source(runtime, 4);
        attach_offscreen(map, device, 16, 16);
        let tracker = ReleaseTracker::new();
        let frame = texture_frame(tex, tracker.registration(tag));
        let regions = [
            region(MLN_DYNAMIC_IMAGE_TARGET_KIND_STYLE_IMAGE, "left", 0, 4, 4),
            region(MLN_DYNAMIC_IMAGE_TARGET_KIND_IMAGE_SOURCE, "overlay", 0, 4, 4),
        ];
        assert_eq!(publish_frame(map, &frame, &regions), MLN_STATUS_OK);
        assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, 1), MLN_STATUS_OK);
        assert_eq!(wait_for_result(map).disposition, MLN_RENDER_RESULT_RENDERED);
        detach_target(map);
        tracker.wait_for(&format!("{tag}c{tag}r"));
        release_map(map);
        dispose(tex);
        dispose(device);
        release(runtime);
    }

    #[cfg(backend_metal)]
    mod metal_images {
        use mln_mtl::objc2::runtime::ProtocolObject;
        use mln_mtl::objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};

        use super::*;

        const SIDE: u32 = 2;

        struct Sheet {
            _image: mln_mtl::MetalImage,
            frame: mln_gpu_image_frame,
        }

        fn sheet(device: &ProtocolObject<dyn MTLDevice>, on_release: mln_gpu_image_release) -> Sheet {
            let image = mln_mtl::MetalImage::allocate(device, mln_gfx::Size::new(2 * SIDE, SIDE)).unwrap();
            let frame = mln_gpu_image_frame {
                size: size_of::<mln_gpu_image_frame>() as u32,
                kind: MLN_GPU_IMAGE_FRAME_KIND_METAL,
                data: mln_gpu_image_frame_data {
                    metal: mln_metal_image_frame { texture: core::ptr::from_ref(image.texture()).cast_mut().cast() },
                },
                ready_sync: NO_SYNC,
                on_release,
            };
            Sheet { _image: image, frame }
        }

        fn create_io_surface_texture(device: mln_gpu_device, width: u32, height: u32) -> mln_gpu_texture {
            // SAFETY: zeros are a valid default for `mln_gpu_texture_export_data`.
            let opts = mln_gpu_texture_options {
                fields: MLN_GPU_TEXTURE_OPTION_EXPORT,
                export_mode: mln_gpu_texture_export {
                    kind: MLN_GPU_TEXTURE_EXPORT_KIND_IO_SURFACE,
                    data: unsafe { core::mem::zeroed() },
                },
                ..sized()
            };
            let mut tex: mln_gpu_texture = MLN_HANDLE_NULL;
            // SAFETY: local arguments.
            assert_eq!(
                unsafe { mln_gpu_texture_create(device, width, height, &raw const opts, &raw mut tex, NO_DIAGNOSTIC) },
                MLN_STATUS_OK
            );
            tex
        }

        #[test]
        fn a_texture_is_released_once_each_of_its_images_has_a_newer_frame() {
            let device = MTLCreateSystemDefaultDevice().expect("a Metal device");
            let runtime = create();
            let map = map_with_images_and_source(runtime, SIDE);
            let tracker = ReleaseTracker::new();
            let first = sheet(&device, tracker.registration('1'));
            let second = sheet(&device, tracker.registration('2'));
            let third = sheet(&device, tracker.registration('3'));

            let left = region(MLN_DYNAMIC_IMAGE_TARGET_KIND_STYLE_IMAGE, "left", 0, SIDE, SIDE);
            let right = region(MLN_DYNAMIC_IMAGE_TARGET_KIND_STYLE_IMAGE, "right", SIDE, SIDE, SIDE);
            assert_eq!(publish_frame(map, &first.frame, &[left, right]), MLN_STATUS_OK);
            assert_eq!(publish_frame(map, &second.frame, &[left]), MLN_STATUS_OK);
            assert_eq!(tracker.snapshot(), "");
            assert_eq!(publish_frame(map, &third.frame, &[right]), MLN_STATUS_OK);
            tracker.wait_for("1c1r");
            assert_eq!(tracker.take(), "1c1r");

            release_map(map);
            release(runtime);
            let mut events = tracker.events.lock();
            while events.len() < 8 {
                tracker.changed.wait(&mut events);
            }
            assert!(events.contains("2c") && events.contains("2r") && events.contains("3c") && events.contains("3r"));
        }

        #[test]
        fn a_rejected_frame_publishes_none_of_its_regions_and_releases_its_texture() {
            let device = MTLCreateSystemDefaultDevice().expect("a Metal device");
            let runtime = create();
            let map = map_with_images_and_source(runtime, SIDE);
            let tracker = ReleaseTracker::new();

            let first = sheet(&device, tracker.registration('f'));
            let left = region(MLN_DYNAMIC_IMAGE_TARGET_KIND_STYLE_IMAGE, "left", 0, SIDE, SIDE);
            let past = region(MLN_DYNAMIC_IMAGE_TARGET_KIND_STYLE_IMAGE, "right", SIDE + 1, SIDE, SIDE);
            let dup = region(MLN_DYNAMIC_IMAGE_TARGET_KIND_STYLE_IMAGE, "left", SIDE, SIDE, SIDE);
            // Synchronous validation failures do not consume `on_release`.
            assert_eq!(publish_frame(map, &first.frame, &[]), MLN_STATUS_INVALID_ARGUMENT);
            assert_eq!(publish_frame(map, &first.frame, &[left, past]), MLN_STATUS_INVALID_ARGUMENT);
            assert_eq!(publish_frame(MLN_HANDLE_NULL, &first.frame, &[left]), MLN_STATUS_INVALID_ARGUMENT);
            assert_eq!(tracker.snapshot(), "");

            assert_eq!(publish_frame(map, &first.frame, &[left]), MLN_STATUS_OK);
            // Asynchronous rejections release the rejected frame while keeping `first` live.
            let dup_frame = sheet(&device, tracker.registration('d'));
            assert_eq!(publish_frame(map, &dup_frame.frame, &[left, dup]), MLN_STATUS_INVALID_ARGUMENT);
            tracker.wait_for("dcdr");
            assert_eq!(tracker.take(), "dcdr");

            let next = sheet(&device, tracker.registration('n'));
            let missing = region(MLN_DYNAMIC_IMAGE_TARGET_KIND_STYLE_IMAGE, "missing", SIDE, SIDE, SIDE);
            assert_eq!(publish_frame(map, &next.frame, &[left, missing]), MLN_STATUS_NOT_FOUND);
            tracker.wait_for("ncnr");
            assert_eq!(tracker.take(), "ncnr");

            release_map(map);
            release(runtime);
            tracker.wait_for("fcfr");
        }

        #[test]
        fn gpu_texture_create_and_publish_to_style_image_and_image_source() {
            let device = create_device(MLN_RENDER_BACKEND_METAL).expect("Metal device");
            let tex = create_texture(device, 2 * SIDE, SIDE);
            let mtl_info = texture_info(tex, MLN_GPU_TEXTURE_KIND_METAL).unwrap();
            // SAFETY: `kind == METAL`.
            assert!(!unsafe { mtl_info.data.metal.texture }.is_null());
            assert_eq!(texture_info(tex, MLN_GPU_TEXTURE_KIND_IO_SURFACE).err(), Some(MLN_STATUS_UNSUPPORTED));

            let io_tex = create_io_surface_texture(device, 2 * SIDE, SIDE);
            let io_info = texture_info(io_tex, MLN_GPU_TEXTURE_KIND_IO_SURFACE).unwrap();
            // SAFETY: `kind == IO_SURFACE`.
            assert!(!unsafe { io_info.data.io_surface.surface }.is_null());

            // Publish to both a style image and an image source, then dispose of the handles early.
            let runtime = create();
            let map = map_with_images_and_source(runtime, SIDE);
            let tracker = ReleaseTracker::new();
            let frame = texture_frame(tex, tracker.registration('t'));
            let regions = [
                region(MLN_DYNAMIC_IMAGE_TARGET_KIND_STYLE_IMAGE, "left", 0, SIDE, SIDE),
                region(MLN_DYNAMIC_IMAGE_TARGET_KIND_IMAGE_SOURCE, "overlay", SIDE, SIDE, SIDE),
            ];
            assert_eq!(publish_frame(map, &frame, &regions), MLN_STATUS_OK);
            dispose(tex);
            dispose(io_tex);
            dispose(device);
            assert_eq!(tracker.snapshot(), "");

            release_map(map);
            release(runtime);
            tracker.wait_for("tctr");
        }

        #[cfg(feature = "layer-raster")]
        #[test]
        fn io_surface_dynamic_image_source_renders_and_releases() {
            use mln_mtl::objc2_metal::{MTLOrigin, MTLRegion, MTLSize, MTLTexture};

            use crate::generated::types::mln_io_surface_image_frame;
            let device = create_device(MLN_RENDER_BACKEND_METAL).expect("Metal device");
            let make_filled = |rgba: [u8; 4]| -> (mln_gpu_texture, *mut c_void) {
                let tex = create_io_surface_texture(device, 4, 4);
                let mtl_info = texture_info(tex, MLN_GPU_TEXTURE_KIND_METAL).unwrap();
                let io_info = texture_info(tex, MLN_GPU_TEXTURE_KIND_IO_SURFACE).unwrap();
                let pixels: Vec<u8> = rgba.iter().copied().cycle().take(4 * 4 * 4).collect();
                let reg = MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize { width: 4, height: 4, depth: 1 },
                };
                // SAFETY: `mtl_info` and `io_info` match `tex`'s live Metal texture and IOSurface.
                unsafe {
                    let mtl_tex = &*mtl_info.data.metal.texture.cast::<ProtocolObject<dyn MTLTexture>>();
                    mtl_tex.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                        reg,
                        0,
                        core::ptr::NonNull::new_unchecked(pixels.as_ptr().cast_mut().cast()),
                        4 * 4,
                    );
                    (tex, io_info.data.io_surface.surface)
                }
            };

            let (green_tex, green_surface) = make_filled([0, 255, 0, 255]);
            let (blue_tex, blue_surface) = make_filled([0, 0, 255, 255]);
            let tracker = ReleaseTracker::new();
            let runtime = create();
            let map = map_with_images_and_source(runtime, SIDE);
            attach_offscreen(map, device, 32, 32);

            let io_frame = |surface, on_release| mln_gpu_image_frame {
                size: size_of::<mln_gpu_image_frame>() as u32,
                kind: MLN_GPU_IMAGE_FRAME_KIND_IO_SURFACE,
                data: mln_gpu_image_frame_data { io_surface: mln_io_surface_image_frame { surface } },
                ready_sync: NO_SYNC,
                on_release,
            };
            let reg = region(MLN_DYNAMIC_IMAGE_TARGET_KIND_IMAGE_SOURCE, "overlay", 0, 4, 4);
            assert_eq!(publish_frame(map, &io_frame(green_surface, tracker.registration('g')), &[reg]), MLN_STATUS_OK);
            assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, 1), MLN_STATUS_OK);
            assert_eq!(wait_for_result(map).disposition, MLN_RENDER_RESULT_RENDERED);
            assert_eq!(read_pixel(map), (MLN_STATUS_OK, Some((32, 32, [0, 255, 0, 255]))));

            assert_eq!(publish_frame(map, &io_frame(blue_surface, NO_RELEASE), &[reg]), MLN_STATUS_OK);
            assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, 2), MLN_STATUS_OK);
            assert_eq!(wait_for_result(map).disposition, MLN_RENDER_RESULT_RENDERED);
            assert_eq!(read_pixel(map), (MLN_STATUS_OK, Some((32, 32, [0, 0, 255, 255]))));
            tracker.wait_for("gcgr");

            detach_target(map);
            release_map(map);
            dispose(green_tex);
            dispose(blue_tex);
            dispose(device);
            release(runtime);
        }

        #[test]
        fn target_detach_and_abandon_release_gpu_frames_and_allow_reattach() {
            let mtl_dev = MTLCreateSystemDefaultDevice().expect("a Metal device");
            let runtime = create();
            let map = map_with_images_and_source(runtime, SIDE);
            let tracker = ReleaseTracker::new();
            let left = region(MLN_DYNAMIC_IMAGE_TARGET_KIND_STYLE_IMAGE, "left", 0, SIDE, SIDE);

            let attach_and_render = |tag: char, token: u64| {
                attach_offscreen(map, MLN_HANDLE_NULL, 16, 16);
                let frame = sheet(&mtl_dev, tracker.registration(tag));
                assert_eq!(publish_frame(map, &frame.frame, &[left]), MLN_STATUS_OK);
                assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, token), MLN_STATUS_OK);
                assert_eq!(wait_for_result(map).disposition, MLN_RENDER_RESULT_RENDERED);
                frame
            };

            // 1. Detach clears published GPU frames while the map stays alive.
            let _first = attach_and_render('d', 1);
            assert_eq!(tracker.snapshot(), "");
            detach_target(map);
            tracker.wait_for("dcdr");
            assert_eq!(tracker.take(), "dcdr");

            // 2. Reattach, publish again, and abandon: also releases GPU frames cleanly.
            let _second = attach_and_render('a', 2);
            let mut abandoned = sized::<mln_render_abandon_result>();
            // SAFETY: local output.
            assert_eq!(unsafe { mln_map_abandon_target(map, false, &raw mut abandoned, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
            tracker.wait_for("acar");
            assert_eq!(tracker.take(), "acar");

            // 3. Reattaching after abandon still accepts fresh GPU frames.
            let _third = attach_and_render('r', 3);
            detach_target(map);
            tracker.wait_for("rcrr");
            release_map(map);
            release(runtime);
        }
    }

    #[cfg(backend_vulkan)]
    #[test]
    fn vulkan_gpu_texture_create_and_publish() {
        use mln_vulkan::ash::vk::{self, Handle as _};

        let Some(device) = create_device(MLN_RENDER_BACKEND_VULKAN) else {
            return;
        };
        let tex = create_texture(device, 4, 4);
        // SAFETY: `kind == VULKAN`.
        let vk_info = unsafe { texture_info(tex, MLN_GPU_TEXTURE_KIND_VULKAN).unwrap().data.vulkan };
        assert_ne!(vk_info.image, 0);
        assert_ne!(vk_info.image_view, 0);
        assert_eq!(vk_info.initial_layout, 0);

        // Transition UNDEFINED -> GENERAL and clear to satisfy the producer contract.
        let ::mln_runtime::Device::Vulkan(vk_dev) = crate::gpu_device::get(device).unwrap() else {
            panic!("expected Vulkan device");
        };
        let ash = vk_dev.ash_device();
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let image = vk::Image::from_raw(vk_info.image);
        let barrier = |old_layout, src_access, dst_access| {
            vk::ImageMemoryBarrier::default()
                .old_layout(old_layout)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range)
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)
        };
        // SAFETY: valid Vulkan device and image allocated on it.
        unsafe {
            let pool = ash
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::TRANSIENT)
                        .queue_family_index(vk_dev.raw().queue_family_index),
                    None,
                )
                .unwrap();
            let cmd = ash
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            ash.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();
            ash.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(vk::ImageLayout::UNDEFINED, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE)],
            );
            ash.cmd_clear_color_image(
                cmd,
                image,
                vk::ImageLayout::GENERAL,
                &vk::ClearColorValue { float32: [0.0, 1.0, 0.0, 1.0] },
                &[range],
            );
            ash.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(vk::ImageLayout::GENERAL, vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ)],
            );
            ash.end_command_buffer(cmd).unwrap();
            let cmds = [cmd];
            vk_dev
                .with_queue(|q| {
                    ash.queue_submit(q, &[vk::SubmitInfo::default().command_buffers(&cmds)], vk::Fence::null())?;
                    ash.queue_wait_idle(q)
                })
                .unwrap();
            ash.destroy_command_pool(pool, None);
        }
        publish_render_and_release_texture(device, tex, 'v');
    }

    #[cfg(backend_gl)]
    #[test]
    fn open_gl_gpu_texture_create_and_publish() {
        let Some(device) = create_device(MLN_RENDER_BACKEND_OPEN_GL) else {
            return;
        };
        let tex = create_texture(device, 4, 4);
        // SAFETY: `kind == OPEN_GL`.
        assert_ne!(unsafe { texture_info(tex, MLN_GPU_TEXTURE_KIND_OPEN_GL).unwrap().data.open_gl.texture }, 0);
        publish_render_and_release_texture(device, tex, 'g');
    }
}
