//! `gpu_device.h`: the GPU devices that render sessions render on.

#[cfg(not(target_family = "wasm"))]
use core::ffi::c_void;

#[cfg(not(target_family = "wasm"))]
use ::mln_runtime::{Adapter, DeviceOptions, GlApi, PowerPreference, SurfaceType};
use ::mln_runtime::{BackendType, Device, GpuSync, SyncKind, SyncKinds};
use mln_style::error::ErrorKind;

use crate::abi;
#[cfg(not(target_family = "wasm"))]
use crate::abi::Fields;
#[cfg(not(target_family = "wasm"))]
use crate::buffer;
#[cfg(not(target_family = "wasm"))]
use crate::callback::{Ownership, UserData};
use crate::error::Error;
#[cfg(not(target_family = "wasm"))]
use crate::generated::abi::KNOWN_GPU_DEVICE_OPTION_FIELDS;
use crate::generated::types;
#[cfg(any(backend_gl, all(backend_webgl, not(feature = "webgpu")), not(target_family = "wasm")))]
use crate::generated::types::MLN_RENDER_BACKEND_OPEN_GL;
#[cfg(any(backend_vulkan, not(target_family = "wasm")))]
use crate::generated::types::MLN_RENDER_BACKEND_VULKAN;
#[cfg(any(feature = "webgpu", not(target_family = "wasm")))]
use crate::generated::types::MLN_RENDER_BACKEND_WEB_GPU;
#[cfg(not(target_family = "wasm"))]
use crate::generated::types::{
    MLN_GPU_DEVICE_OPTION_ADAPTER_INDEX, MLN_GPU_DEVICE_OPTION_ADAPTER_LUID, MLN_GPU_DEVICE_OPTION_ADAPTER_UUID,
    MLN_GPU_DEVICE_OPTION_BACKEND, MLN_GPU_DEVICE_OPTION_OPEN_GL_CLIENT_API,
    MLN_GPU_DEVICE_OPTION_OPEN_GL_SINGLE_CONTEXT, MLN_GPU_DEVICE_OPTION_POWER_PREFERENCE,
    MLN_GPU_POWER_PREFERENCE_HIGH_PERFORMANCE, MLN_GPU_POWER_PREFERENCE_LOW_POWER, MLN_OPEN_GL_CLIENT_API_GL,
    MLN_OPEN_GL_CLIENT_API_GLES, MLN_RENDER_TARGET_KIND_FLAG_METAL_LAYER, MLN_RENDER_TARGET_KIND_FLAG_WAYLAND_SURFACE,
    MLN_RENDER_TARGET_KIND_FLAG_WIN32_WINDOW, MLN_RENDER_TARGET_KIND_FLAG_XLIB_WINDOW, mln_queue_lock,
    mln_render_target_kind_flags, mln_user_data_release,
};
use crate::generated::types::{
    MLN_RENDER_TARGET_KIND_FLAG_OFFSCREEN, mln_diagnostic, mln_gpu_device, mln_gpu_device_capabilities,
    mln_gpu_device_descriptor, mln_gpu_device_native_context, mln_gpu_device_options, mln_gpu_sync,
    mln_gpu_sync_kind_flags, mln_render_backend, mln_render_backend_flags, mln_status,
};
use crate::handles::{self, HandleKind, HandleTable};

static DEVICES: HandleTable<Device> = HandleTable::new(HandleKind::GpuDevice);

/// The backends that this build draws with on this platform, each with its
/// `mln_render_backend` and its flag.
pub(crate) const BACKENDS: &[(BackendType, mln_render_backend, mln_render_backend_flags)] = &[
    #[cfg(backend_metal)]
    (BackendType::Metal, types::MLN_RENDER_BACKEND_METAL, types::MLN_RENDER_BACKEND_FLAG_METAL),
    #[cfg(backend_vulkan)]
    (BackendType::Vulkan, MLN_RENDER_BACKEND_VULKAN, types::MLN_RENDER_BACKEND_FLAG_VULKAN),
    #[cfg(backend_d3d12)]
    (BackendType::D3D12, types::MLN_RENDER_BACKEND_D3D12, types::MLN_RENDER_BACKEND_FLAG_D3D12),
    // OpenGL comes through EGL, and on Windows through WGL.
    #[cfg(backend_gl)]
    (BackendType::OpenGL, MLN_RENDER_BACKEND_OPEN_GL, types::MLN_RENDER_BACKEND_FLAG_OPEN_GL),
    #[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
    (BackendType::WebGPU, MLN_RENDER_BACKEND_WEB_GPU, types::MLN_RENDER_BACKEND_FLAG_WEB_GPU),
    // A browser build has one of the two.
    #[cfg(backend_webgpu)]
    (BackendType::WebGPU, MLN_RENDER_BACKEND_WEB_GPU, types::MLN_RENDER_BACKEND_FLAG_WEB_GPU),
    #[cfg(all(backend_webgl, not(feature = "webgpu")))]
    (BackendType::OpenGL, MLN_RENDER_BACKEND_OPEN_GL, types::MLN_RENDER_BACKEND_FLAG_OPEN_GL),
];

/// The window and layer kinds that this library takes, each with its
/// target kind flag.
#[cfg(not(target_family = "wasm"))]
pub(crate) const SURFACE_KINDS: &[(SurfaceType, mln_render_target_kind_flags)] = &[
    (SurfaceType::MetalLayer, MLN_RENDER_TARGET_KIND_FLAG_METAL_LAYER),
    (SurfaceType::D3d12Composition, types::MLN_RENDER_TARGET_KIND_FLAG_D3D12_COMPOSITION),
    (SurfaceType::Win32, MLN_RENDER_TARGET_KIND_FLAG_WIN32_WINDOW),
    (SurfaceType::Xlib, MLN_RENDER_TARGET_KIND_FLAG_XLIB_WINDOW),
    (SurfaceType::Wayland, MLN_RENDER_TARGET_KIND_FLAG_WAYLAND_SURFACE),
    (SurfaceType::AndroidNdk, types::MLN_RENDER_TARGET_KIND_FLAG_ANDROID_WINDOW),
    (SurfaceType::OhosNdk, types::MLN_RENDER_TARGET_KIND_FLAG_OHOS_WINDOW),
];

/// `mln_library_capabilities.render_backends`.
pub(crate) fn supported_backend_mask() -> mln_render_backend_flags {
    BACKENDS.iter().fold(0, |mask, (_, _, flag)| mask | flag)
}

/// The device that `device` names, or `None` for the null handle.
pub(crate) fn resolve(device: mln_gpu_device) -> Result<Option<Device>, Error> {
    if device == handles::NULL { Ok(None) } else { Ok(Some(Device::clone(&*DEVICES.get(device)?))) }
}

/// The device that `device` names, rejecting the null handle.
pub(crate) fn get(device: mln_gpu_device) -> Result<Device, Error> {
    Ok(Device::clone(&*DEVICES.get(device)?))
}

/// The callbacks run inside the queue's mutex, which a session on the same
/// queue takes again to submit.
#[cfg(backend_vulkan)]
const QUEUE_LOCK_REENTRY: &str = "the C API cannot be called from a queue lock callback";

/// A host's `mln_queue_lock`, which a Vulkan device holds around its queue
/// calls. Once accepted, it releases its user data when the device goes.
#[cfg(not(target_family = "wasm"))]
pub(crate) struct HostQueueLock {
    #[cfg_attr(
        not(backend_vulkan),
        expect(dead_code, reason = "only a Vulkan device calls the host's queue lock; other builds still check it")
    )]
    lock: unsafe extern "C" fn(*mut c_void),
    #[cfg_attr(
        not(backend_vulkan),
        expect(dead_code, reason = "only a Vulkan device calls the host's queue lock; other builds still check it")
    )]
    unlock: unsafe extern "C" fn(*mut c_void),
    user_data: UserData,
    release: mln_user_data_release,
    ownership: Ownership,
}

#[cfg(not(target_family = "wasm"))]
impl HostQueueLock {
    /// Checks a caller's queue lock: both callbacks or neither, and no user
    /// data to release without them. `None` for no lock.
    pub(crate) fn new(lock: &mln_queue_lock) -> Result<Option<HostQueueLock>, Error> {
        match (lock.lock, lock.unlock) {
            (Some(lock_fn), Some(unlock_fn)) => Ok(Some(HostQueueLock {
                lock: lock_fn,
                unlock: unlock_fn,
                user_data: UserData::new(lock.user_data),
                release: lock.release_user_data,
                ownership: Ownership::default(),
            })),
            (None, None) if lock.release_user_data.is_some() => {
                Err(Error::invalid_argument("a disabled queue lock must not retain user data"))
            }
            (None, None) => Ok(None),
            _ => Err(Error::invalid_argument("a queue lock needs both its lock and unlock callbacks")),
        }
    }

    /// Takes the user data: dropping the lock from here on releases it.
    pub(crate) fn accept(&self) {
        self.ownership.accept();
    }
}

#[cfg(backend_vulkan)]
impl mln_vulkan::QueueLock for HostQueueLock {
    /// Refuses once the process is exiting, when the host's runtime may be
    /// gone: the queue call that wanted the lock then fails.
    fn lock(&self) -> bool {
        if crate::process_exit::exiting() {
            return false;
        }
        let _forbid = crate::export::ForbidReentry::enter(QUEUE_LOCK_REENTRY);
        // SAFETY: the host's callback, with its user data, as the header
        // promises.
        unsafe { (self.lock)(self.user_data.get()) };
        true
    }

    /// Gives back a lock that `lock` took, even once the process is exiting,
    /// so that no host thread waits for it forever.
    fn unlock(&self) {
        let _forbid = crate::export::ForbidReentry::enter(QUEUE_LOCK_REENTRY);
        // SAFETY: as for `lock`.
        unsafe { (self.unlock)(self.user_data.get()) }
    }
}

#[cfg(not(target_family = "wasm"))]
impl std::fmt::Debug for HostQueueLock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostQueueLock").finish_non_exhaustive()
    }
}

#[cfg(not(target_family = "wasm"))]
impl Drop for HostQueueLock {
    fn drop(&mut self) {
        if self.ownership.is_owned()
            && let Some(release) = self.release
            && !crate::process_exit::exiting()
        {
            // SAFETY: the host's release, called once, after the last call.
            unsafe { release(self.user_data.get()) }
        }
    }
}

/// What a caller's `mln_gpu_device_options` ask for.
#[cfg(not(target_family = "wasm"))]
#[derive(Debug, Default)]
struct Request {
    backend: Option<BackendType>,
    options: DeviceOptions,
    client_api: Option<u32>,
    single_context: Option<bool>,
    queue_lock: Option<HostQueueLock>,
}

/// A caller's checked `mln_gpu_device_options`.
///
/// # Safety
///
/// `options` is null or points to a readable struct of the size it declares,
/// whose buffer views are readable.
#[cfg(not(target_family = "wasm"))]
unsafe fn request(options: *const mln_gpu_device_options) -> Result<Request, Error> {
    if options.is_null() {
        return Ok(Request::default());
    }
    // SAFETY: non-null, and the caller's contract.
    let options = unsafe { abi::read_sized(options) }?;
    let fields = Fields::new(options.fields, KNOWN_GPU_DEVICE_OPTION_FIELDS, "mln_gpu_device_options.fields")?;
    let backend = fields
        .get(MLN_GPU_DEVICE_OPTION_BACKEND, options.backend)
        .map(|backend| match backend {
            types::MLN_RENDER_BACKEND_METAL => Ok(BackendType::Metal),
            MLN_RENDER_BACKEND_VULKAN => Ok(BackendType::Vulkan),
            MLN_RENDER_BACKEND_OPEN_GL => Ok(BackendType::OpenGL),
            MLN_RENDER_BACKEND_WEB_GPU => Ok(BackendType::WebGPU),
            types::MLN_RENDER_BACKEND_D3D12 => Ok(BackendType::D3D12),
            _ => Err(Error::invalid_argument("mln_gpu_device_options.backend is invalid")),
        })
        .transpose()?;
    let id = |view, name: &str, size: usize| -> Result<Vec<u8>, Error> {
        // SAFETY: the caller's contract.
        let bytes = unsafe { buffer::bytes(view, name) }?;
        if bytes.len() != size {
            return Err(Error::invalid_argument(format!("{name} must be {size} bytes")));
        }
        Ok(bytes.to_vec())
    };
    let mut adapters = Vec::new();
    if let Some(index) = fields.get(MLN_GPU_DEVICE_OPTION_ADAPTER_INDEX, options.adapter_index) {
        adapters.push(Adapter::Index(index as usize));
    }
    if let Some(view) = fields.get(MLN_GPU_DEVICE_OPTION_ADAPTER_UUID, options.adapter_uuid) {
        let uuid = id(view, "mln_gpu_device_options.adapter_uuid", 16)?;
        adapters.push(Adapter::Uuid(uuid.try_into().unwrap_or_default()));
    }
    if let Some(view) = fields.get(MLN_GPU_DEVICE_OPTION_ADAPTER_LUID, options.adapter_luid) {
        let luid = id(view, "mln_gpu_device_options.adapter_luid", 8)?;
        adapters.push(Adapter::Luid(luid.try_into().unwrap_or_default()));
    }
    if adapters.len() > 1 {
        return Err(Error::invalid_argument("mln_gpu_device_options names the GPU more than once"));
    }
    let client_api = fields.get(MLN_GPU_DEVICE_OPTION_OPEN_GL_CLIENT_API, options.open_gl_client_api);
    let gl_api = match client_api {
        None => GlApi::default(),
        Some(MLN_OPEN_GL_CLIENT_API_GLES) => GlApi::Gles,
        Some(MLN_OPEN_GL_CLIENT_API_GL) => GlApi::Gl,
        Some(_) => {
            return Err(Error::invalid_argument("mln_gpu_device_options.open_gl_client_api must name an OpenGL API"));
        }
    };
    let single_context = fields.get(MLN_GPU_DEVICE_OPTION_OPEN_GL_SINGLE_CONTEXT, options.open_gl_single_context);
    let power_preference = match fields.get(MLN_GPU_DEVICE_OPTION_POWER_PREFERENCE, options.power_preference) {
        None => PowerPreference::Default,
        Some(MLN_GPU_POWER_PREFERENCE_LOW_POWER) => PowerPreference::LowPower,
        Some(MLN_GPU_POWER_PREFERENCE_HIGH_PERFORMANCE) => PowerPreference::HighPerformance,
        Some(_) => return Err(Error::invalid_argument("mln_gpu_device_options.power_preference is invalid")),
    };
    Ok(Request {
        backend,
        options: DeviceOptions {
            adapter: adapters.pop(),
            gl_api,
            gl_single_context: single_context.unwrap_or(false),
            power_preference,
        },
        client_api,
        single_context,
        queue_lock: HostQueueLock::new(&options.queue_lock)?,
    })
}

/// Fails with `MLN_STATUS_UNSUPPORTED` for OpenGL options that a device of
/// `backend` can't take: only an OpenGL device reads them. The OpenGL device
/// itself fails to create where it can't render with the client API.
#[cfg(not(target_family = "wasm"))]
fn check_open_gl_options(request: &Request, backend: BackendType) -> Result<(), Error> {
    if (request.client_api.is_some() || request.single_context.is_some()) && backend != BackendType::OpenGL {
        return Err(Error::new(ErrorKind::Unsupported, "only an OpenGL device takes OpenGL options"));
    }
    Ok(())
}

/// The device that `request` asks for, and the queue lock it took, which
/// takes its user data once the device has a handle.
#[cfg(not(target_family = "wasm"))]
fn create(request: Request) -> Result<(Device, Option<std::sync::Arc<HostQueueLock>>), Error> {
    if let Some(backend) = request.backend {
        if !BACKENDS.iter().any(|(built, _, _)| *built == backend) {
            return Err(Error::new(ErrorKind::Unsupported, format!("this build draws with no {backend:?}")));
        }
        check_open_gl_options(&request, backend)?;
        if request.queue_lock.is_some() && backend != BackendType::Vulkan {
            return Err(Error::new(ErrorKind::Unsupported, "only a Vulkan device takes a queue lock"));
        }
    }
    let device = match request.backend {
        Some(backend) => Device::with_backend(backend, request.options)?,
        None => Device::new(request.options)?,
    };
    check_open_gl_options(&request, device.backend())?;
    match (request.queue_lock, device) {
        (None, device) => Ok((device, None)),
        #[cfg(backend_vulkan)]
        (Some(lock), Device::Vulkan(device)) => {
            let lock = std::sync::Arc::new(lock);
            let device = device
                .with_queue_lock(std::sync::Arc::<HostQueueLock>::clone(&lock))
                .map_err(crate::error::from_gfx)?;
            Ok((Device::Vulkan(device), Some(lock)))
        }
        (Some(_), _) => Err(Error::new(ErrorKind::Unsupported, "only a Vulkan device takes a queue lock")),
    }
}

/// `mln_gpu_device_create()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_gpu_device_create(
    options: *const mln_gpu_device_options,
    out_device: *mut mln_gpu_device,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        #[cfg(target_family = "wasm")]
        {
            if !options.is_null() {
                // SAFETY: non-null, and the caller's contract.
                let _ = unsafe { abi::read_sized(options) }?;
            }
            // SAFETY: the caller's contract.
            let _out_device = unsafe { handles::out_handle(out_device, "out_device") }?;
            Err(Error::new(
                ErrorKind::Unsupported,
                "the browser makes WebGPU devices asynchronously, and WebGL2 contexts on canvases: attach without a \
                 device, or wrap your WebGL2 context",
            ))
        }
        #[cfg(not(target_family = "wasm"))]
        {
            // SAFETY: the caller's contract.
            let request = unsafe { request(options) }?;
            // SAFETY: the caller's contract.
            let out_device = unsafe { handles::out_handle(out_device, "out_device") }?;
            let (device, lock) = create(request)?;
            *out_device = DEVICES.insert(device.into())?;
            if let Some(lock) = lock {
                lock.accept();
            }
            Ok(())
        }
    })
}

/// The `mln_gpu_sync_kind` of each kind.
pub(crate) const SYNC_KINDS: &[(SyncKind, u32, mln_gpu_sync_kind_flags)] = &[
    (SyncKind::CpuComplete, types::MLN_GPU_SYNC_CPU_COMPLETE, types::MLN_GPU_SYNC_KIND_FLAG_CPU_COMPLETE),
    (SyncKind::OpenGlFence, types::MLN_GPU_SYNC_OPEN_GL_FENCE, types::MLN_GPU_SYNC_KIND_FLAG_OPEN_GL_FENCE),
    (SyncKind::QueueOrder, types::MLN_GPU_SYNC_QUEUE_ORDER, types::MLN_GPU_SYNC_KIND_FLAG_QUEUE_ORDER),
    (
        SyncKind::VulkanTimelineSemaphore,
        types::MLN_GPU_SYNC_VULKAN_TIMELINE_SEMAPHORE,
        types::MLN_GPU_SYNC_KIND_FLAG_VULKAN_TIMELINE_SEMAPHORE,
    ),
    (SyncKind::SyncFd, types::MLN_GPU_SYNC_SYNC_FD, types::MLN_GPU_SYNC_KIND_FLAG_SYNC_FD),
    (
        SyncKind::MetalSharedEvent,
        types::MLN_GPU_SYNC_METAL_SHARED_EVENT,
        types::MLN_GPU_SYNC_KIND_FLAG_METAL_SHARED_EVENT,
    ),
    (SyncKind::D3d12Fence, types::MLN_GPU_SYNC_D3D12_FENCE, types::MLN_GPU_SYNC_KIND_FLAG_D3D12_FENCE),
];

/// The flags of `kinds`.
pub(crate) fn sync_flags(kinds: SyncKinds) -> mln_gpu_sync_kind_flags {
    SYNC_KINDS.iter().filter(|(kind, _, _)| kinds.contains(*kind)).fold(0, |flags, (_, _, flag)| flags | flag)
}

/// The kinds that `flags` names.
#[cfg(has_acquired_frames)]
pub(crate) fn sync_kinds(flags: mln_gpu_sync_kind_flags) -> SyncKinds {
    SYNC_KINDS
        .iter()
        .filter(|(_, _, flag)| flags & flag != 0)
        .fold(SyncKinds::NONE, |kinds, (kind, _, _)| kinds.with(*kind))
}

/// The `mln_gpu_sync_kind` of `kind`.
pub(crate) fn sync_kind_value(kind: SyncKind) -> u32 {
    SYNC_KINDS.iter().find(|(known, _, _)| *known == kind).map_or(0, |(_, value, _)| *value)
}

/// The kind that a `mln_gpu_sync_kind` names.
#[cfg(has_acquired_frames)]
pub(crate) fn sync_kind_of(value: u32) -> Option<SyncKind> {
    SYNC_KINDS.iter().find(|(_, known, _)| *known == value).map(|(kind, _, _)| *kind)
}

/// `sync` as the header's `mln_gpu_sync`.
pub(crate) fn c_sync(sync: GpuSync) -> mln_gpu_sync {
    mln_gpu_sync {
        size: size_of::<mln_gpu_sync>() as u32,
        kind: sync_kind_value(sync.kind),
        handle: sync.handle,
        value: sync.value,
    }
}

/// The descriptor of a sync file that `handle` names, an `int` widened with
/// or without its sign: `None` for -1, as Vulkan exports for a semaphore
/// that is already signaled.
///
/// Fails with [`ErrorKind::InvalidArgument`] for another negative value, or
/// one that is no `int`.
pub(crate) fn sync_file_descriptor(handle: u64) -> Result<Option<i32>, Error> {
    let fd = i32::try_from(handle as i64).ok().or_else(|| (handle == u64::from(u32::MAX)).then_some(-1));
    match fd {
        Some(-1) => Ok(None),
        Some(fd) if fd >= 0 => Ok(Some(fd)),
        _ => Err(Error::invalid_argument("a sync file's handle must be a file descriptor, or -1")),
    }
}

/// The capabilities of `device`.
fn capabilities(device: &Device) -> mln_gpu_device_capabilities {
    let backend = device.backend();
    #[cfg(target_family = "wasm")]
    let mut target_kinds = {
        let mut flags = types::MLN_RENDER_TARGET_KIND_FLAG_WEB_CANVAS;
        if backend == BackendType::OpenGL {
            flags |= MLN_RENDER_TARGET_KIND_FLAG_OFFSCREEN;
        }
        flags
    };
    #[cfg(not(target_family = "wasm"))]
    let mut target_kinds = SURFACE_KINDS
        .iter()
        .filter(|(surface, _)| device.presents_to(*surface))
        .fold(MLN_RENDER_TARGET_KIND_FLAG_OFFSCREEN, |kinds, (_, flag)| kinds | flag);
    let mut sync = SyncKinds::NONE;
    #[cfg(backend_vulkan)]
    if let Device::Vulkan(vulkan) = device {
        if vulkan.presents() {
            target_kinds |= types::MLN_RENDER_TARGET_KIND_FLAG_VULKAN_SURFACE;
        }
        target_kinds |= types::MLN_RENDER_TARGET_KIND_FLAG_VULKAN_BORROWED_TEXTURES;
        let plan = vulkan.sync_kinds();
        sync = plan.producer.union(plan.consumer);
    }
    #[cfg(backend_gl)]
    if let Device::Gl(gl) = device
        && gl.is_host()
    {
        target_kinds |= types::MLN_RENDER_TARGET_KIND_FLAG_OPEN_GL_SURFACE
            | types::MLN_RENDER_TARGET_KIND_FLAG_OPEN_GL_BORROWED_TEXTURES;
        let plan = mln_gl::BorrowedTextures::sync_kinds();
        sync = plan.producer.union(plan.consumer);
    }
    #[cfg(backend_webgl)]
    if device.is_wrapped_web_gl() {
        target_kinds |= types::MLN_RENDER_TARGET_KIND_FLAG_WEB_GL_BORROWED_TEXTURES;
        let plan = mln_gl::BorrowedTextures::sync_kinds();
        sync = plan.producer.union(plan.consumer);
    }
    #[cfg(backend_d3d12)]
    if let Device::D3d12(_) = device {
        target_kinds |= types::MLN_RENDER_TARGET_KIND_FLAG_D3D12_BORROWED_TEXTURES;
        let plan = mln_d3d12::BorrowedTextures::sync_kinds();
        sync = plan.producer.union(plan.consumer);
    }
    #[cfg(backend_metal)]
    if let Device::Metal(metal) = device {
        target_kinds |= types::MLN_RENDER_TARGET_KIND_FLAG_METAL_BORROWED_TEXTURES;
        let plan = mln_mtl::BorrowedTextures::sync_kinds(metal);
        sync = plan.producer.union(plan.consumer);
    }
    let exports = device.export_kinds();
    if !exports.is_empty() {
        target_kinds |= types::MLN_RENDER_TARGET_KIND_FLAG_EXPORTED_RING;
        let plan = device.export_sync_kinds();
        sync = sync.union(plan.producer).union(plan.consumer);
    }
    mln_gpu_device_capabilities {
        size: size_of::<mln_gpu_device_capabilities>() as u32,
        backend: BACKENDS.iter().find(|(built, _, _)| *built == backend).map_or(0, |(_, value, _)| *value),
        target_kinds,
        export_kinds: crate::render_target::export_flags(exports),
        sync_kinds: sync_flags(sync),
        depth_stencil_formats: depth_stencil_flags(device.depth_stencil_formats()),
        depth_export_kinds: crate::render_target::export_flags(device.depth_export_kinds()),
    }
}

/// The `mln_depth_stencil_format_flags` of `formats`.
fn depth_stencil_flags(formats: ::mln_runtime::DepthStencilFormats) -> types::mln_depth_stencil_format_flags {
    formats.iter().fold(0, |flags, format| {
        flags
            | match format {
                ::mln_runtime::DepthStencilFormat::Depth24Stencil8 => {
                    types::MLN_DEPTH_STENCIL_FORMAT_FLAG_DEPTH24_STENCIL8
                }
                ::mln_runtime::DepthStencilFormat::Depth32FloatStencil8 => {
                    types::MLN_DEPTH_STENCIL_FORMAT_FLAG_DEPTH32_FLOAT_STENCIL8
                }
            }
    })
}

/// `mln_gpu_device_get_capabilities()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_gpu_device_get_capabilities(
    device: mln_gpu_device,
    out_capabilities: *mut mln_gpu_device_capabilities,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(out_capabilities), {
        let device = DEVICES.get(device)?;
        // SAFETY: the caller's contract.
        unsafe { abi::write_sized(out_capabilities, &capabilities(&device)) }
    })
}

/// `mln_gpu_device_wrap()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_gpu_device_wrap(
    descriptor: *const mln_gpu_device_descriptor,
    out_device: *mut mln_gpu_device,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let descriptor = unsafe { abi::read_sized(descriptor) }?;
        // SAFETY: each arm reads the variant that `kind` names, and the caller
        // promises `out_device` and the variant's pointers follow the header.
        unsafe {
            match descriptor.kind {
                #[cfg(backend_vulkan)]
                types::MLN_GPU_DEVICE_KIND_VULKAN => wrap_vulkan(descriptor.data.vulkan, out_device),
                #[cfg(backend_metal)]
                types::MLN_GPU_DEVICE_KIND_METAL => wrap_metal(descriptor.data.metal, out_device),
                #[cfg(backend_d3d12)]
                types::MLN_GPU_DEVICE_KIND_D3D12 => wrap_d3d12(descriptor.data.d3d12, out_device),
                #[cfg(all(backend_gl, windows))]
                types::MLN_GPU_DEVICE_KIND_WGL => wrap_wgl(descriptor.data.wgl, out_device),
                #[cfg(all(backend_gl, unix))]
                types::MLN_GPU_DEVICE_KIND_EGL => wrap_egl(descriptor.data.egl, out_device),
                #[cfg(backend_webgl)]
                types::MLN_GPU_DEVICE_KIND_WEB_GL => wrap_web_gl(descriptor.data.web_gl, out_device),
                #[cfg(backend_webgpu)]
                types::MLN_GPU_DEVICE_KIND_WEB_GPU => wrap_web_gpu(descriptor.data.web_gpu, out_device),
                types::MLN_GPU_DEVICE_KIND_VULKAN..=types::MLN_GPU_DEVICE_KIND_WEB_GPU => {
                    let _ = handles::out_handle(out_device, "out_device")?;
                    Err(Error::new(ErrorKind::Unsupported, "this GPU device kind is not supported by this build"))
                }
                _ => Err(Error::invalid_argument("mln_gpu_device_descriptor.kind is invalid")),
            }
        }
    })
}

/// Wraps a host Vulkan device and graphics queue.
///
/// # Safety
///
/// `descriptor` and `out_device` follow the header's contract.
#[cfg(backend_vulkan)]
unsafe fn wrap_vulkan(
    descriptor: types::mln_vulkan_device_descriptor,
    out_device: *mut mln_gpu_device,
) -> Result<(), Error> {
    use mln_vulkan::ash::vk::{self, Handle as _};
    let context = descriptor.context;
    let name = "mln_vulkan_device_descriptor.context";
    for (pointer, field) in [
        (context.instance, "instance"),
        (context.physical_device, "physical_device"),
        (context.device, "device"),
        (context.graphics_queue, "graphics_queue"),
    ] {
        if pointer.is_null() {
            return Err(Error::invalid_argument(format!("{name}.{field} must not be null")));
        }
    }
    // SAFETY: the caller's contract.
    let enabled_extensions =
        unsafe { vulkan_extensions(descriptor.enabled_extensions, descriptor.enabled_extension_count) }?;
    let lock = HostQueueLock::new(&descriptor.queue_lock)?;
    // SAFETY: the caller's contract.
    let out_device = unsafe { handles::out_handle(out_device, "out_device") }?;
    // SAFETY: function pointers that the header names, or null.
    let (get_instance_proc_addr, get_device_proc_addr) = unsafe {
        (
            core::mem::transmute::<*mut c_void, Option<vk::PFN_vkGetInstanceProcAddr>>(context.get_instance_proc_addr),
            core::mem::transmute::<*mut c_void, Option<vk::PFN_vkGetDeviceProcAddr>>(context.get_device_proc_addr),
        )
    };
    let lock = lock.map(std::sync::Arc::new);
    let queue_lock = lock.clone().map(|lock| -> std::sync::Arc<dyn mln_vulkan::QueueLock> { lock });
    // SAFETY: the caller's contract.
    let enabled_features = unsafe { vulkan_features(descriptor.enabled_features) }?;
    let host = mln_vulkan::HostDevice {
        get_instance_proc_addr,
        get_device_proc_addr,
        instance: vk::Instance::from_raw(context.instance as u64),
        physical_device: vk::PhysicalDevice::from_raw(context.physical_device as u64),
        device: vk::Device::from_raw(context.device as u64),
        queue_family_index: context.graphics_queue_family_index,
        queue: vk::Queue::from_raw(context.graphics_queue as u64),
        queue_lock,
        enabled_extensions,
        enabled_features,
    };
    // SAFETY: the host's live objects, which outlive the device and its
    // sessions (the header's contract).
    let device = unsafe { mln_vulkan::Device::from_raw(host) }.map_err(crate::error::from_gfx)?;
    *out_device = DEVICES.insert(Device::Vulkan(device).into())?;
    // The user data is the caller's until the call succeeds.
    if let Some(lock) = lock {
        lock.accept();
    }
    Ok(())
}

/// The names of the device extensions that a host lists: `count` views at
/// `extensions`, each the text of a name.
///
/// # Safety
///
/// `extensions` is null or points to `count` readable views, whose data is
/// readable.
#[cfg(backend_vulkan)]
unsafe fn vulkan_extensions(
    extensions: *const types::mln_buffer_view,
    count: usize,
) -> Result<Vec<std::ffi::CString>, Error> {
    let name = "mln_vulkan_device_descriptor.enabled_extensions";
    if count == 0 {
        return Ok(Vec::new());
    }
    if extensions.is_null() {
        return Err(Error::invalid_argument(format!("{name} must not be null")));
    }
    // SAFETY: the caller's contract.
    let views = unsafe { core::slice::from_raw_parts(extensions, count) };
    views
        .iter()
        .map(|view| {
            // SAFETY: the caller's contract.
            let text = unsafe { buffer::text(*view, name) }?;
            std::ffi::CString::new(text)
                .map_err(|_| Error::invalid_argument(format!("{name} must not hold a NUL character")))
        })
        .collect()
}

/// The device features that a host reports: those of `features`, a
/// `VkPhysicalDeviceFeatures2` chain, or none when it's null.
///
/// # Safety
///
/// `features` is null or points to a readable `VkPhysicalDeviceFeatures2`,
/// whose `pNext` chain ends, and whose structures are each readable as the
/// type that their `sType` names.
#[cfg(backend_vulkan)]
unsafe fn vulkan_features(features: *const c_void) -> Result<mln_vulkan::EnabledFeatures, Error> {
    use mln_vulkan::ash::vk;
    let mut enabled = mln_vulkan::EnabledFeatures::default();
    if features.is_null() {
        return Ok(enabled);
    }
    let head = features.cast::<vk::PhysicalDeviceFeatures2<'_>>();
    // SAFETY: the caller's contract: every structure begins with its
    // `sType`.
    if unsafe { (*head.cast::<vk::BaseInStructure<'_>>()).s_type } != vk::StructureType::PHYSICAL_DEVICE_FEATURES_2 {
        return Err(Error::invalid_argument(
            "mln_vulkan_device_descriptor.enabled_features must be a VkPhysicalDeviceFeatures2",
        ));
    }
    // SAFETY: as above, a `VkPhysicalDeviceFeatures2`.
    enabled.features = unsafe { (*head).features };
    // SAFETY: as above.
    let mut next = unsafe { (*head).p_next }.cast_const().cast::<vk::BaseInStructure<'_>>();
    while !next.is_null() {
        // SAFETY: as above, each structure of the chain is readable as the
        // type its `sType` names.
        let timeline = unsafe {
            match (*next).s_type {
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => {
                    Some((*next.cast::<vk::PhysicalDeviceVulkan12Features<'_>>()).timeline_semaphore)
                }
                vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES => {
                    Some((*next.cast::<vk::PhysicalDeviceTimelineSemaphoreFeatures<'_>>()).timeline_semaphore)
                }
                _ => None,
            }
        };
        if timeline == Some(vk::TRUE) {
            enabled.timeline_semaphore = true;
        }
        // SAFETY: as above.
        next = unsafe { (*next).p_next };
    }
    Ok(enabled)
}

/// Wraps a host Metal device and optional command queue.
///
/// # Safety
///
/// `descriptor` and `out_device` follow the header's contract.
#[cfg(backend_metal)]
unsafe fn wrap_metal(
    descriptor: types::mln_metal_device_descriptor,
    out_device: *mut mln_gpu_device,
) -> Result<(), Error> {
    if descriptor.device.is_null() {
        return Err(Error::invalid_argument("mln_metal_device_descriptor.device must not be null"));
    }
    // SAFETY: the caller's contract.
    let out_device = unsafe { handles::out_handle(out_device, "out_device") }?;
    // SAFETY: the host's device and queue, which the device retains.
    let device = unsafe { mln_mtl::Device::from_raw(descriptor.device, descriptor.command_queue) }
        .map_err(crate::error::from_gfx)?;
    *out_device = DEVICES.insert(Device::Metal(device).into())?;
    Ok(())
}

/// Wraps a host D3D12 device and direct command queue.
///
/// # Safety
///
/// `descriptor` and `out_device` follow the header's contract.
#[cfg(backend_d3d12)]
unsafe fn wrap_d3d12(
    descriptor: types::mln_d3d12_device_descriptor,
    out_device: *mut mln_gpu_device,
) -> Result<(), Error> {
    use mln_d3d12::windows::Win32::Graphics::Direct3D12::{ID3D12CommandQueue, ID3D12Device};
    use mln_d3d12::windows::core::{IUnknown, Interface};
    for (pointer, field) in [(descriptor.device, "device"), (descriptor.command_queue, "command_queue")] {
        if pointer.is_null() {
            return Err(Error::invalid_argument(format!("mln_d3d12_device_descriptor.{field} must not be null")));
        }
    }
    // SAFETY: the caller's contract.
    let out_device = unsafe { handles::out_handle(out_device, "out_device") }?;
    // SAFETY: the host's live COM objects, as the header promises;
    // the casts add the device's references.
    let (device, queue) = unsafe {
        let device = IUnknown::from_raw_borrowed(&descriptor.device).map(Interface::cast::<ID3D12Device>);
        let queue = IUnknown::from_raw_borrowed(&descriptor.command_queue).map(Interface::cast::<ID3D12CommandQueue>);
        (device, queue)
    };
    let (Some(Ok(device)), Some(Ok(queue))) = (device, queue) else {
        return Err(Error::invalid_argument(
            "mln_d3d12_device_descriptor names no ID3D12Device and ID3D12CommandQueue",
        ));
    };
    let device = mln_d3d12::Device::wrap(device, queue).map_err(crate::error::from_gfx)?;
    *out_device = DEVICES.insert(Device::D3d12(device).into())?;
    Ok(())
}

/// Wraps a host EGL context's share group.
///
/// # Safety
///
/// `egl` and `out_device` follow the header's contract.
#[cfg(all(backend_gl, unix))]
unsafe fn wrap_egl(egl: types::mln_egl_context_descriptor, out_device: *mut mln_gpu_device) -> Result<(), Error> {
    for (pointer, field) in [(egl.display, "display"), (egl.config, "config"), (egl.share_context, "share_context")] {
        if pointer.is_null() {
            return Err(Error::invalid_argument(format!("mln_egl_context_descriptor.{field} must not be null")));
        }
    }
    // SAFETY: the caller's contract.
    let out_device = unsafe { handles::out_handle(out_device, "out_device") }?;
    let pointer =
        |pointer: *mut c_void| core::ptr::NonNull::new(pointer).ok_or_else(|| Error::invalid_argument("null"));
    // SAFETY: the host's live display, config, context, and optional
    // `eglGetProcAddress` (the header's contract).
    let device = unsafe {
        mln_gl::Device::from_raw_with_proc_address(
            pointer(egl.display)?,
            pointer(egl.config)?,
            pointer(egl.share_context)?,
            egl.get_proc_address,
        )
    }
    .map_err(crate::error::from_gfx)?;
    *out_device = DEVICES.insert(Device::Gl(device).into())?;
    Ok(())
}

/// Wraps a host WGL context's share group.
///
/// # Safety
///
/// `wgl` and `out_device` follow the header's contract.
#[cfg(all(backend_gl, windows))]
unsafe fn wrap_wgl(wgl: types::mln_wgl_context_descriptor, out_device: *mut mln_gpu_device) -> Result<(), Error> {
    for (pointer, field) in [(wgl.device_context, "device_context"), (wgl.share_context, "share_context")] {
        if pointer.is_null() {
            return Err(Error::invalid_argument(format!("mln_wgl_context_descriptor.{field} must not be null")));
        }
    }
    // SAFETY: the caller's contract.
    let out_device = unsafe { handles::out_handle(out_device, "out_device") }?;
    let pointer =
        |pointer: *mut c_void| core::ptr::NonNull::new(pointer).ok_or_else(|| Error::invalid_argument("null"));
    // SAFETY: the host's live device context and context, and its
    // `wglGetProcAddress` or null (the header's contract).
    let device = unsafe {
        mln_gl::Device::from_wgl(pointer(wgl.device_context)?, pointer(wgl.share_context)?, wgl.get_proc_address)
    }
    .map_err(crate::error::from_gfx)?;
    *out_device = DEVICES.insert(Device::Gl(device).into())?;
    Ok(())
}

/// Wraps a host WebGL2 context.
///
/// # Safety
///
/// `out_device` is null or valid for the header's use of it.
#[cfg(backend_webgl)]
unsafe fn wrap_web_gl(
    web_gl: types::mln_web_gl_context_descriptor,
    out_device: *mut mln_gpu_device,
) -> Result<(), Error> {
    if web_gl.context == 0 {
        return Err(Error::invalid_argument("mln_web_gl_context_descriptor.context must not be 0"));
    }
    // SAFETY: the caller's contract.
    let out_device = unsafe { handles::out_handle(out_device, "out_device") }?;
    let context = crate::web::required(web_gl.context, "mln_web_gl_context_descriptor.context")?;
    *out_device = DEVICES.insert(Device::web_gl(&context)?.into())?;
    Ok(())
}

/// Wraps a host browser WebGPU `GPUDevice`.
///
/// # Safety
///
/// `out_device` is null or valid for the header's use of it.
#[cfg(backend_webgpu)]
unsafe fn wrap_web_gpu(
    web_gpu: types::mln_web_gpu_device_descriptor,
    out_device: *mut mln_gpu_device,
) -> Result<(), Error> {
    if web_gpu.device == 0 {
        return Err(Error::invalid_argument("mln_web_gpu_device_descriptor.device must not be 0"));
    }
    // SAFETY: the caller's contract.
    let out_device = unsafe { handles::out_handle(out_device, "out_device") }?;
    let device = crate::web::required(web_gpu.device, "mln_web_gpu_device_descriptor.device")?;
    *out_device = DEVICES.insert(Device::web_gpu(&device)?.into())?;
    Ok(())
}

/// `mln_gpu_device_get_native_context()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_gpu_device_get_native_context(
    device: mln_gpu_device,
    out_context: *mut mln_gpu_device_native_context,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(out_context), {
        // SAFETY: the caller's contract.
        unsafe { abi::check_out_size(out_context) }?;
        let (kind, data) = native_context(&*DEVICES.get(device)?)?;
        let context =
            mln_gpu_device_native_context { size: size_of::<mln_gpu_device_native_context>() as u32, kind, data };
        // SAFETY: the caller's contract.
        unsafe { abi::write_sized(out_context, &context) }
    })
}

/// The kind and native objects of `device`, a Vulkan or D3D12 device's.
///
/// Each variant starts from zeros, so that no stale bytes past it reach the
/// caller.
fn native_context(
    device: &Device,
) -> Result<(types::mln_gpu_device_kind, types::mln_gpu_device_native_context_data), Error> {
    match device {
        #[cfg(backend_vulkan)]
        Device::Vulkan(vulkan) => {
            use mln_vulkan::ash::vk::Handle as _;
            let raw = vulkan.raw();
            // SAFETY: zeros are a valid value of each variant.
            let mut data: types::mln_gpu_device_native_context_data = unsafe { core::mem::zeroed() };
            data.vulkan = types::mln_vulkan_context_descriptor {
                instance: raw.instance.as_raw() as *mut c_void,
                physical_device: raw.physical_device.as_raw() as *mut c_void,
                device: raw.device.as_raw() as *mut c_void,
                graphics_queue: raw.queue.as_raw() as *mut c_void,
                graphics_queue_family_index: raw.queue_family_index,
                get_instance_proc_addr: raw.get_instance_proc_addr as *mut c_void,
                get_device_proc_addr: raw.get_device_proc_addr as *mut c_void,
            };
            Ok((types::MLN_GPU_DEVICE_KIND_VULKAN, data))
        }
        #[cfg(backend_d3d12)]
        Device::D3d12(d3d12) => {
            use mln_d3d12::windows::core::Interface as _;
            // SAFETY: zeros are a valid value of each variant.
            let mut data: types::mln_gpu_device_native_context_data = unsafe { core::mem::zeroed() };
            data.d3d12 = types::mln_d3d12_device_descriptor {
                device: d3d12.device().as_raw(),
                command_queue: d3d12.queue().as_raw(),
            };
            Ok((types::MLN_GPU_DEVICE_KIND_D3D12, data))
        }
        _ => Err(Error::new(ErrorKind::Unsupported, "the device renders with neither Vulkan nor D3D12")),
    }
}

/// Disposes of `device`, as `mln_handle_dispose()` does. Sessions on the
/// device hold it until they end.
pub(crate) fn dispose(device: mln_gpu_device) -> Result<(), Error> {
    DEVICES.retire(device).map(drop)
}

#[cfg(test)]
#[cfg(not(target_family = "wasm"))]
mod tests {
    use super::*;
    use crate::generated::types::{MLN_STATUS_INVALID_ARGUMENT, MLN_STATUS_UNSUPPORTED, mln_buffer_view};

    fn options(fields: u32) -> mln_gpu_device_options {
        // SAFETY: zeros are a valid `mln_gpu_device_options`.
        let mut options: mln_gpu_device_options = unsafe { core::mem::zeroed() };
        options.size = size_of::<mln_gpu_device_options>() as u32;
        options.fields = fields;
        options
    }

    fn view(bytes: &[u8]) -> mln_buffer_view {
        mln_buffer_view { data: bytes.as_ptr().cast(), size: bytes.len() }
    }

    fn checked(options: &mln_gpu_device_options) -> Result<Request, Error> {
        // SAFETY: local options and buffers.
        unsafe { request(options) }
    }

    #[test]
    fn options_name_a_backend_and_at_most_one_gpu() {
        let uuid = [7u8; 16];
        let mut named = options(MLN_GPU_DEVICE_OPTION_BACKEND | MLN_GPU_DEVICE_OPTION_ADAPTER_UUID);
        named.backend = MLN_RENDER_BACKEND_VULKAN;
        named.adapter_uuid = view(&uuid);
        let request = checked(&named).unwrap();
        assert_eq!(request.backend, Some(BackendType::Vulkan));
        assert_eq!(request.options.adapter, Some(Adapter::Uuid(uuid)));
        // SAFETY: null options.
        assert!(unsafe { super::request(core::ptr::null()) }.unwrap().options.adapter.is_none());

        let invalid = |options: mln_gpu_device_options| crate::error::error_status(&checked(&options).unwrap_err());
        let mut short = options(MLN_GPU_DEVICE_OPTION_ADAPTER_LUID);
        short.adapter_luid = view(&uuid[..7]);
        assert_eq!(invalid(short), MLN_STATUS_INVALID_ARGUMENT);
        let mut twice = options(MLN_GPU_DEVICE_OPTION_ADAPTER_INDEX | MLN_GPU_DEVICE_OPTION_ADAPTER_UUID);
        twice.adapter_uuid = view(&uuid);
        assert_eq!(invalid(twice), MLN_STATUS_INVALID_ARGUMENT);
        assert_eq!(invalid(options(MLN_GPU_DEVICE_OPTION_BACKEND)), MLN_STATUS_INVALID_ARGUMENT);
        assert_eq!(invalid(options(MLN_GPU_DEVICE_OPTION_OPEN_GL_CLIENT_API)), MLN_STATUS_INVALID_ARGUMENT);
        assert_eq!(invalid(options(MLN_GPU_DEVICE_OPTION_POWER_PREFERENCE)), MLN_STATUS_INVALID_ARGUMENT);
        assert_eq!(invalid(options(1 << 31)), MLN_STATUS_INVALID_ARGUMENT);
    }

    #[test]
    fn open_gl_options_need_an_open_gl_device() {
        let request = |client_api, single_context| Request { client_api, single_context, ..Request::default() };
        let status = |request: &Request, backend| {
            check_open_gl_options(request, backend).map_err(|e| crate::error::error_status(&e))
        };
        assert_eq!(status(&request(Some(MLN_OPEN_GL_CLIENT_API_GLES), Some(false)), BackendType::OpenGL), Ok(()));
        assert_eq!(status(&request(Some(MLN_OPEN_GL_CLIENT_API_GL), Some(true)), BackendType::OpenGL), Ok(()));
        assert_eq!(
            status(&request(Some(MLN_OPEN_GL_CLIENT_API_GLES), None), BackendType::Vulkan),
            Err(MLN_STATUS_UNSUPPORTED)
        );
        assert_eq!(status(&request(None, Some(false)), BackendType::Vulkan), Err(MLN_STATUS_UNSUPPORTED));
    }

    #[test]
    fn open_gl_options_reach_the_device_options() {
        let mut desktop =
            options(MLN_GPU_DEVICE_OPTION_OPEN_GL_CLIENT_API | MLN_GPU_DEVICE_OPTION_OPEN_GL_SINGLE_CONTEXT);
        desktop.open_gl_client_api = MLN_OPEN_GL_CLIENT_API_GL;
        desktop.open_gl_single_context = true;
        let request = checked(&desktop).unwrap();
        assert_eq!(request.options.gl_api, GlApi::Gl);
        assert!(request.options.gl_single_context);
        assert_eq!(checked(&options(0)).unwrap().options, DeviceOptions::default());
    }

    #[test]
    fn a_power_preference_reaches_the_device_options() {
        let preference = |value| {
            let mut options = options(MLN_GPU_DEVICE_OPTION_POWER_PREFERENCE);
            options.power_preference = value;
            checked(&options).unwrap().options.power_preference
        };
        assert_eq!(preference(MLN_GPU_POWER_PREFERENCE_LOW_POWER), PowerPreference::LowPower);
        assert_eq!(preference(MLN_GPU_POWER_PREFERENCE_HIGH_PERFORMANCE), PowerPreference::HighPerformance);
        assert_eq!(checked(&options(0)).unwrap().options.power_preference, PowerPreference::Default);
    }

    #[test]
    fn the_mask_names_each_backend_once() {
        let mask = supported_backend_mask();
        assert_eq!(mask.count_ones() as usize, BACKENDS.len());
        let metal = types::MLN_RENDER_BACKEND_FLAG_METAL;
        assert_eq!(mask & metal != 0, cfg!(backend_metal));
    }

    #[test]
    fn wrap_rejects_malformed_descriptors() {
        let descriptor = |kind: u32, data: types::mln_gpu_device_descriptor_data| mln_gpu_device_descriptor {
            size: size_of::<mln_gpu_device_descriptor>() as u32,
            kind,
            data,
        };
        let wrap = |desc: *const mln_gpu_device_descriptor| {
            let mut out = handles::NULL;
            // SAFETY: local or null descriptor and valid output handle.
            let status = unsafe { mln_gpu_device_wrap(desc, &raw mut out, core::ptr::null_mut()) };
            assert_eq!(out, handles::NULL);
            status
        };
        let fake = core::ptr::without_provenance_mut::<c_void>(1);
        // SAFETY: zeroed union is valid for initializing inactive fields.
        let zero: types::mln_gpu_device_descriptor_data = unsafe { core::mem::zeroed() };
        let expected = |supported: bool| if supported { MLN_STATUS_INVALID_ARGUMENT } else { MLN_STATUS_UNSUPPORTED };
        let cases: &[(&str, mln_gpu_device_descriptor, mln_status)] = &[
            (
                "undersized",
                mln_gpu_device_descriptor {
                    size: (size_of::<mln_gpu_device_descriptor>() - 1) as u32,
                    kind: types::MLN_GPU_DEVICE_KIND_WEB_GL,
                    data: types::mln_gpu_device_descriptor_data {
                        web_gl: types::mln_web_gl_context_descriptor { context: 1 },
                    },
                },
                MLN_STATUS_INVALID_ARGUMENT,
            ),
            ("zero kind", descriptor(0, zero), MLN_STATUS_INVALID_ARGUMENT),
            ("unknown kind", descriptor(u32::MAX, zero), MLN_STATUS_INVALID_ARGUMENT),
            (
                "vulkan null handles",
                descriptor(types::MLN_GPU_DEVICE_KIND_VULKAN, zero),
                expected(cfg!(backend_vulkan)),
            ),
            ("metal null device", descriptor(types::MLN_GPU_DEVICE_KIND_METAL, zero), expected(cfg!(backend_metal))),
            ("d3d12 null handles", descriptor(types::MLN_GPU_DEVICE_KIND_D3D12, zero), expected(cfg!(backend_d3d12))),
            (
                "d3d12 null queue",
                descriptor(
                    types::MLN_GPU_DEVICE_KIND_D3D12,
                    types::mln_gpu_device_descriptor_data {
                        d3d12: types::mln_d3d12_device_descriptor {
                            device: fake,
                            command_queue: core::ptr::null_mut(),
                        },
                    },
                ),
                expected(cfg!(backend_d3d12)),
            ),
            (
                "wgl null handles",
                descriptor(types::MLN_GPU_DEVICE_KIND_WGL, zero),
                expected(cfg!(all(backend_gl, windows))),
            ),
            (
                "egl null handles",
                descriptor(types::MLN_GPU_DEVICE_KIND_EGL, zero),
                expected(cfg!(all(backend_gl, unix))),
            ),
            ("web_gl zero handle", descriptor(types::MLN_GPU_DEVICE_KIND_WEB_GL, zero), expected(cfg!(backend_webgl))),
            (
                "web_gpu zero handle",
                descriptor(types::MLN_GPU_DEVICE_KIND_WEB_GPU, zero),
                expected(cfg!(backend_webgpu)),
            ),
        ];
        assert_eq!(wrap(core::ptr::null()), MLN_STATUS_INVALID_ARGUMENT);
        for (name, desc, expected) in cases {
            assert_eq!(wrap(core::ptr::from_ref(desc)), *expected, "{name}");
        }
    }

    #[cfg(backend_vulkan)]
    #[test]
    fn a_vulkan_hosts_features_come_from_its_features2_chain() {
        use mln_vulkan::ash::vk;
        let read = |features: *const c_void| {
            // SAFETY: null or a live chain of the test's.
            unsafe { vulkan_features(features) }
        };
        let none = read(core::ptr::null()).unwrap();
        assert_eq!(none.features.sampler_anisotropy, vk::FALSE);
        assert!(!none.timeline_semaphore);

        let mut skipped = vk::PhysicalDeviceVulkan11Features::default().multiview(true);
        let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);
        let features = vk::PhysicalDeviceFeatures2::default()
            .features(vk::PhysicalDeviceFeatures::default().sampler_anisotropy(true))
            .push_next(&mut timeline)
            .push_next(&mut skipped);
        let enabled = read(core::ptr::from_ref(&features).cast()).unwrap();
        assert_eq!(enabled.features.sampler_anisotropy, vk::TRUE);
        assert_eq!(enabled.features.wide_lines, vk::FALSE);
        assert!(enabled.timeline_semaphore);

        let mut vulkan_12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
        let features = vk::PhysicalDeviceFeatures2::default().push_next(&mut vulkan_12);
        assert!(read(core::ptr::from_ref(&features).cast()).unwrap().timeline_semaphore);

        let features = vk::PhysicalDeviceFeatures2::default();
        assert!(!read(core::ptr::from_ref(&features).cast()).unwrap().timeline_semaphore);
    }

    #[cfg(backend_vulkan)]
    #[test]
    fn wrap_rejects_vulkan_features_that_arent_a_features2() {
        use mln_vulkan::ash::vk;
        let fake = core::ptr::without_provenance_mut::<c_void>(1);
        let vulkan_12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
        // SAFETY: zeros are a valid `mln_gpu_device_descriptor_data`.
        let mut data: types::mln_gpu_device_descriptor_data = unsafe { core::mem::zeroed() };
        data.vulkan = types::mln_vulkan_device_descriptor {
            context: types::mln_vulkan_context_descriptor {
                instance: fake,
                physical_device: fake,
                device: fake,
                graphics_queue: fake,
                graphics_queue_family_index: 0,
                get_instance_proc_addr: core::ptr::null_mut(),
                get_device_proc_addr: core::ptr::null_mut(),
            },
            // SAFETY: zeros are a valid `mln_queue_lock`, which holds none.
            queue_lock: unsafe { core::mem::zeroed() },
            enabled_extensions: core::ptr::null(),
            enabled_extension_count: 0,
            enabled_features: core::ptr::from_ref(&vulkan_12).cast(),
        };
        let descriptor = mln_gpu_device_descriptor {
            size: size_of::<mln_gpu_device_descriptor>() as u32,
            kind: types::MLN_GPU_DEVICE_KIND_VULKAN,
            data,
        };
        let mut out = handles::NULL;
        // SAFETY: a local descriptor, which fails before it reads the fake
        // handles, and a valid output handle.
        let status = unsafe { mln_gpu_device_wrap(&raw const descriptor, &raw mut out, core::ptr::null_mut()) };
        assert_eq!(status, MLN_STATUS_INVALID_ARGUMENT);
        assert_eq!(out, handles::NULL);
    }
}
