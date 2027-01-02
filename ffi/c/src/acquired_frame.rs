//! The frames of a borrowed or exported ring that the host acquires
//! (`render_target.h`), and their textures (`texture.h`).

use core::ffi::c_void;
#[cfg(has_acquired_frames)]
use std::sync::Arc;
#[cfg(has_acquired_frames)]
use std::sync::atomic::{AtomicU32, Ordering};

#[cfg(has_exported_rings)]
use ::mln_runtime::ExportedImage;
#[cfg(any(backend_metal, backend_vulkan, backend_d3d12, backend_gl, has_exported_rings))]
use ::mln_runtime::FrameDepth;
#[cfg(any(backend_metal, backend_vulkan, backend_d3d12, backend_gl))]
use ::mln_runtime::NativeTexture;
#[cfg(has_acquired_frames)]
use ::mln_runtime::{AcquiredFrame, ConsumerSync, FrameTexture, FrameTextureKind, FrameView, GpuSync, SyncKind};
use mln_style::error::ErrorKind;
#[cfg(has_acquired_frames)]
use parking_lot::Mutex;

use crate::error::Error;
#[cfg(backend_d3d12)]
use crate::generated::types::mln_d3d12_texture_frame;
#[cfg(backend_metal)]
use crate::generated::types::mln_metal_texture_frame;
#[cfg(has_exported_rings)]
use crate::generated::types::{
    MLN_ACQUIRED_FRAME_TEXTURE_KIND_ANDROID_HARDWARE_BUFFER, MLN_ACQUIRED_FRAME_TEXTURE_KIND_DMA_BUF,
    MLN_ACQUIRED_FRAME_TEXTURE_KIND_DXGI_SHARED_TEXTURE, mln_android_hardware_buffer_frame, mln_dma_buf_frame,
    mln_dma_buf_plane, mln_dxgi_shared_texture_frame, mln_io_surface_frame, mln_opaque_fd_frame,
};
#[cfg(has_acquired_frames)]
use crate::generated::types::{
    MLN_ACQUIRED_FRAME_TEXTURE_KIND_D3D12, MLN_ACQUIRED_FRAME_TEXTURE_KIND_IO_SURFACE,
    MLN_ACQUIRED_FRAME_TEXTURE_KIND_METAL, MLN_ACQUIRED_FRAME_TEXTURE_KIND_OPAQUE_FD, mln_acquired_frame_texture_data,
};
#[cfg(backend_gl)]
use crate::generated::types::{MLN_ACQUIRED_FRAME_TEXTURE_KIND_OPEN_GL, mln_open_gl_texture_frame};
#[cfg(backend_vulkan)]
use crate::generated::types::{MLN_ACQUIRED_FRAME_TEXTURE_KIND_VULKAN, mln_vulkan_texture_frame};
#[cfg(backend_webgl)]
use crate::generated::types::{MLN_ACQUIRED_FRAME_TEXTURE_KIND_WEB_GL, mln_web_gl_texture_frame};
use crate::generated::types::{
    mln_acquired_frame, mln_acquired_frame_info, mln_acquired_frame_texture, mln_acquired_frame_texture_kind,
    mln_diagnostic, mln_gpu_sync, mln_map, mln_render_frame_result, mln_status,
};
#[cfg(has_acquired_frames)]
use crate::handles::{HandleKind, HandleTable};
use crate::{abi, handles, map};
#[cfg(has_acquired_frames)]
use crate::{gpu_device, render_session};

#[cfg(not(has_acquired_frames))]
fn invalid_frame(frame: mln_acquired_frame) -> Error {
    if frame == handles::NULL {
        Error::invalid_argument("mln_acquired_frame handle must not be null")
    } else {
        Error::invalid_argument("mln_acquired_frame handle was never created by this process")
    }
}

/// An acquired frame, until the host releases or discards it.
#[cfg(has_acquired_frames)]
struct FrameObject {
    frame: Mutex<Held>,
    /// The views that keep the frame in place.
    views: AtomicU32,
    /// Fallback scale factor from the map when a frame result carries no view.
    fallback_scale_factor: f64,
    /// The planes of an exported dmabuf, which `mln_dma_buf_frame.planes`
    /// points into while the frame lives.
    #[cfg(has_exported_rings)]
    dma_buf_planes: Vec<mln_dma_buf_plane>,
    /// The web object handles of a WebGL2 frame's color and depth textures,
    /// kept alive until the frame and all its views end.
    #[cfg(backend_webgl)]
    web_gl_textures: Option<WebGlTextures>,
}

#[cfg(backend_webgl)]
struct WebGlTextures {
    color: crate::web::OwnedWebObject,
    depth: Option<crate::web::OwnedWebObject>,
}

/// What a frame's handle holds.
#[cfg(has_acquired_frames)]
#[derive(Default)]
struct Held {
    /// The frame, until the host releases or discards it.
    frame: Option<AcquiredFrame>,
    /// A frame that the host discarded while a view was open on it, which
    /// the session takes back once the last view ends.
    discarded: Option<AcquiredFrame>,
}

#[cfg(has_acquired_frames)]
impl Held {
    fn as_ref(&self) -> Option<&AcquiredFrame> {
        self.frame.as_ref()
    }

    fn take(&mut self) -> Option<AcquiredFrame> {
        self.frame.take()
    }
}

#[cfg(has_acquired_frames)]
static FRAMES: HandleTable<FrameObject> = HandleTable::new(HandleKind::AcquiredFrame);

fn unsupported(message: impl Into<std::borrow::Cow<'static, str>>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

#[cfg(has_acquired_frames)]
fn target_lost() -> Error {
    Error::new(ErrorKind::TargetLost, "the render session failed, or was detached, abandoned, or disposed")
}

/// Runs `read` on the frame `frame` names.
#[cfg(has_acquired_frames)]
fn with_frame<R>(
    frame: mln_acquired_frame,
    read: impl FnOnce(&FrameObject, &AcquiredFrame) -> Result<R, Error>,
) -> Result<R, Error> {
    let object = FRAMES.get(frame)?;
    let held = object.frame.lock();
    let acquired = held.as_ref().ok_or_else(|| Error::invalid_state("acquired frame was already released"))?;
    read(&object, acquired)
}

/// Runs `read` on the frame `frame` names, while its session can still
/// render: the frame's objects are valid until then.
#[cfg(has_acquired_frames)]
fn with_live_frame<R>(
    frame: mln_acquired_frame,
    read: impl FnOnce(&FrameObject, &AcquiredFrame) -> Result<R, Error>,
) -> Result<R, Error> {
    with_frame(frame, |object, acquired| {
        if !acquired.session_live() {
            return Err(target_lost());
        }
        read(object, acquired)
    })
}

/// `mln_map_acquire_frame()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_acquire_frame(
    map: mln_map,
    out_frame: *mut mln_acquired_frame,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let out_frame = unsafe { handles::out_handle(out_frame, "out_frame") }?;
        let map = map::resolve(map)?;
        #[cfg(not(has_acquired_frames))]
        {
            let _ = (out_frame, map);
            Err(unsupported("this build does not support ring targets"))
        }
        #[cfg(has_acquired_frames)]
        {
            let Some(frame) = map.map.acquire_frame()? else {
                return Ok(());
            };
            #[cfg(has_exported_rings)]
            let dma_buf_planes = match frame.texture().map(|texture| &texture.kind) {
                Some(FrameTextureKind::Exported(ExportedImage::DmaBuf { planes, .. })) => planes
                    .iter()
                    .map(|plane| mln_dma_buf_plane {
                        fd: plane.fd.as_raw(),
                        offset: plane.offset,
                        stride: plane.stride,
                    })
                    .collect(),
                _ => Vec::new(),
            };
            #[cfg(backend_webgl)]
            let web_gl_textures = match frame.texture().map(|texture| &texture.kind) {
                Some(FrameTextureKind::WebGl { texture, depth, .. }) => Some(WebGlTextures {
                    color: crate::web::OwnedWebObject::new(texture.raw().clone().into()),
                    depth: depth.as_ref().map(|depth| crate::web::OwnedWebObject::new(depth.raw().clone().into())),
                }),
                _ => None,
            };
            let fallback_scale_factor = map.map.snapshot().map_or(1.0, |snap| snap.view.extent.scale_factor);
            let frame = FrameObject {
                frame: Mutex::new(Held { frame: Some(frame), discarded: None }),
                views: AtomicU32::new(0),
                fallback_scale_factor,
                #[cfg(has_exported_rings)]
                dma_buf_planes,
                #[cfg(backend_webgl)]
                web_gl_textures,
            };
            // A frame that gets no handle drops, which gives it back.
            *out_frame = FRAMES.insert(Arc::new(frame))?;
            Ok(())
        }
    })
}

/// `mln_acquired_frame_get_result()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_acquired_frame_get_result(
    frame: mln_acquired_frame,
    out_result: *mut mln_render_frame_result,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(out_result), {
        // SAFETY: the caller's contract.
        unsafe { abi::check_out_size(out_result) }?;
        #[cfg(not(has_acquired_frames))]
        {
            Err(invalid_frame(frame))
        }
        #[cfg(has_acquired_frames)]
        {
            let result = with_frame(frame, |_, acquired| Ok(render_session::frame_result(acquired.result())))?;
            // SAFETY: the caller's contract.
            unsafe { abi::write_sized(out_result, &result) }
        }
    })
}

/// The texture of `acquired`.
#[cfg(has_acquired_frames)]
fn frame_texture(acquired: &AcquiredFrame) -> Result<&FrameTexture, Error> {
    acquired.texture().ok_or_else(|| unsupported("the frame has no texture"))
}

/// `mln_acquired_frame_get_info()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_acquired_frame_get_info(
    frame: mln_acquired_frame,
    out_info: *mut mln_acquired_frame_info,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(out_info), {
        // SAFETY: the caller's contract.
        unsafe { abi::check_out_size(out_info) }?;
        #[cfg(not(has_acquired_frames))]
        {
            Err(invalid_frame(frame))
        }
        #[cfg(has_acquired_frames)]
        {
            let info = with_frame(frame, |object, acquired| {
                let texture = frame_texture(acquired)?;
                let scale_factor = acquired
                    .result()
                    .view
                    .as_ref()
                    .map_or(object.fallback_scale_factor, |view| view.extent.scale_factor);
                Ok(mln_acquired_frame_info {
                    size: size_of::<mln_acquired_frame_info>() as u32,
                    width: texture.size.width,
                    height: texture.size.height,
                    scale_factor,
                    slot: acquired.slot() as u32,
                })
            })?;
            // SAFETY: the caller's contract.
            unsafe { abi::write_sized(out_info, &info) }
        }
    })
}

/// The info of `frame`, which must answer `mln_acquired_frame_get_info()`.
#[cfg(test)]
#[cfg(any(windows, all(target_os = "android", any(backend_vulkan, backend_gl))))]
pub(crate) fn frame_info(frame: mln_acquired_frame) -> mln_acquired_frame_info {
    let mut info = render_session::tests::sized::<mln_acquired_frame_info>();
    // SAFETY: a local output.
    let status = unsafe { mln_acquired_frame_get_info(frame, &raw mut info, core::ptr::null_mut()) };
    assert_eq!(status, crate::generated::types::MLN_STATUS_OK);
    info
}

/// The texture of `kind` that `frame` has, through
/// `mln_acquired_frame_get_texture()`, or the status that it fails with.
#[cfg(test)]
#[cfg(any(windows, all(target_os = "android", any(backend_vulkan, backend_gl))))]
pub(crate) fn texture_of(
    frame: mln_acquired_frame,
    kind: mln_acquired_frame_texture_kind,
) -> Result<mln_acquired_frame_texture_data, mln_status> {
    let mut texture = render_session::tests::sized::<mln_acquired_frame_texture>();
    // SAFETY: a local output.
    let status = unsafe { mln_acquired_frame_get_texture(frame, kind, &raw mut texture, core::ptr::null_mut()) };
    if status != crate::generated::types::MLN_STATUS_OK {
        return Err(status);
    }
    assert_eq!(texture.kind, kind);
    Ok(texture.data)
}

/// `mln_acquired_frame_get_producer_sync()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_acquired_frame_get_producer_sync(
    frame: mln_acquired_frame,
    out_sync: *mut mln_gpu_sync,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(out_sync), {
        // SAFETY: the caller's contract.
        unsafe { abi::check_out_size(out_sync) }?;
        #[cfg(not(has_acquired_frames))]
        {
            Err(invalid_frame(frame))
        }
        #[cfg(has_acquired_frames)]
        {
            let sync = with_live_frame(frame, |_, acquired| Ok(acquired.producer_sync()))?;
            // SAFETY: the caller's contract.
            unsafe { abi::write_sized(out_sync, &gpu_device::c_sync(sync)) }
        }
    })
}

/// The kind of the host's consumer `sync`, a known one, and a sync file of
/// -1 as a finished read.
#[cfg(has_acquired_frames)]
fn consumer_kind(sync: GpuSync) -> Result<GpuSync, Error> {
    if sync.kind == SyncKind::SyncFd && gpu_device::sync_file_descriptor(sync.handle)?.is_none() {
        return Ok(GpuSync::of(SyncKind::CpuComplete));
    }
    Ok(sync)
}

/// The host's consumer sync, which takes the sync file it names.
///
/// # Safety
///
/// A sync file's descriptor, which [`consumer_kind`] checked, is the host's
/// to hand over.
#[cfg(has_acquired_frames)]
unsafe fn consumer_sync(sync: GpuSync) -> ConsumerSync {
    #[cfg(unix)]
    if sync.kind == SyncKind::SyncFd {
        use std::os::fd::FromRawFd as _;
        let file = gpu_device::sync_file_descriptor(sync.handle)
            .ok()
            .flatten()
            // SAFETY: the caller's contract.
            .map(|fd| unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) });
        return ConsumerSync { sync, sync_file: file };
    }
    ConsumerSync::of(sync)
}

/// `mln_acquired_frame_release()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_acquired_frame_release(
    frame: mln_acquired_frame,
    consumer_completion: *const mln_gpu_sync,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        if frame == handles::NULL {
            return Err(Error::invalid_argument("frame must be a live acquired frame handle"));
        }
        if consumer_completion.is_null() {
            return Err(Error::invalid_argument("consumer_completion must not be null"));
        }
        #[cfg(not(has_acquired_frames))]
        {
            Err(invalid_frame(frame))
        }
        #[cfg(has_acquired_frames)]
        {
            // SAFETY: the caller's contract.
            let sync = unsafe { abi::read_sized(consumer_completion) }?;
            let kind = gpu_device::sync_kind_of(sync.kind);
            if kind.is_some_and(|kind| kind.names_object() && kind != SyncKind::SyncFd) && sync.handle == 0 {
                return Err(Error::invalid_argument("consumer synchronization must have a nonzero handle"));
            }
            // A sync file of -1 is a finished read, which every session takes.
            let consumer =
                kind.map(|kind| consumer_kind(GpuSync { kind, handle: sync.handle, value: sync.value })).transpose()?;
            let object = FRAMES.get(frame)?;
            let mut held = object.frame.lock();
            if object.views.load(Ordering::Acquire) != 0 {
                return Err(Error::new(ErrorKind::Busy, "acquired frame has active borrowed views"));
            }
            let acquired = held.as_ref().ok_or_else(|| Error::invalid_state("acquired frame was already released"))?;
            let Some(consumer) = consumer.filter(|consumer| acquired.accepts(consumer.kind)) else {
                return Err(unsupported("render backend does not support this gpu sync kind"));
            };
            let acquired = held.take().ok_or_else(|| Error::invalid_state("acquired frame was already released"))?;
            drop(held);
            let _ = FRAMES.remove(frame);
            // SAFETY: the host hands over a sync file with a release that
            // succeeds, which this is from here on.
            let consumer = unsafe { consumer_sync(consumer) };
            acquired.release(consumer).map_err(|(_, _, error)| error)
        }
    })
}

/// Gives up `frame` without a consumer sync, as `mln_handle_dispose()` does.
/// A frame that was released or disposed of already leaves nothing to do.
pub(crate) fn dispose(frame: mln_acquired_frame) -> Result<(), Error> {
    #[cfg(not(has_acquired_frames))]
    {
        Err(invalid_frame(frame))
    }
    #[cfg(has_acquired_frames)]
    {
        let Some(object) = FRAMES.find(frame)? else { return Ok(()) };
        let mut held = object.frame.lock();
        // A release that runs at the same time took the frame first.
        let Some(acquired) = held.take() else { return Ok(()) };
        let _ = FRAMES.remove(frame);
        // A view keeps the frame's sync objects in place until it ends.
        if object.views.load(Ordering::Acquire) != 0 {
            held.discarded = Some(acquired);
            return Ok(());
        }
        drop(held);
        acquired.discard();
        Ok(())
    }
}

/// A view's scope: the frame it holds in place, and the session's count of
/// it.
#[cfg(has_acquired_frames)]
struct ViewScope(Arc<FrameObject>, FrameView);

/// `mln_acquired_frame_view_begin()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_acquired_frame_view_begin(
    frame: mln_acquired_frame,
    out_scope: *mut *mut c_void,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        if out_scope.is_null() {
            return Err(Error::invalid_argument("out_scope must not be null"));
        }
        #[cfg(not(has_acquired_frames))]
        {
            Err(invalid_frame(frame))
        }
        #[cfg(has_acquired_frames)]
        {
            let object = FRAMES.get(frame)?;
            let view = {
                let held = object.frame.lock();
                let acquired =
                    held.as_ref().ok_or_else(|| Error::invalid_state("acquired frame was already released"))?;
                // The session counts the view, and checks that it can still
                // render, in one step with an abandon's check of the count.
                let view = acquired.view()?;
                object.views.fetch_add(1, Ordering::AcqRel);
                view
            };
            let scope = Box::into_raw(Box::new(ViewScope(object, view)));
            // SAFETY: non-null, and the caller's contract.
            unsafe { out_scope.write(scope.cast()) };
            Ok(())
        }
    })
}

/// `mln_acquired_frame_view_end()`.
///
/// # Safety
///
/// `scope` is null or a scope that `mln_acquired_frame_view_begin()` gave
/// and no call ended yet.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_acquired_frame_view_end(scope: *mut c_void) {
    #[cfg(not(has_acquired_frames))]
    let _ = scope;
    #[cfg(has_acquired_frames)]
    {
        if scope.is_null() {
            return;
        }
        // SAFETY: the caller's contract: a scope of `view_begin`, ended once.
        let ViewScope(object, view) = *unsafe { Box::from_raw(scope.cast::<ViewScope>()) };
        crate::export::catch_and_log(|| {
            let mut held = object.frame.lock();
            drop(view);
            let discarded = (object.views.fetch_sub(1, Ordering::AcqRel) == 1).then(|| held.discarded.take()).flatten();
            drop(held);
            if let Some(frame) = discarded {
                frame.discard();
            }
        });
    }
}

#[cfg(has_acquired_frames)]
fn different_backend() -> Error {
    unsupported("the frame's texture is of a different render backend")
}

#[cfg(has_exported_rings)]
fn other_export() -> Error {
    unsupported("the frame's ring shares its textures in another way")
}

/// `mln_acquired_frame_get_texture()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_acquired_frame_get_texture(
    frame: mln_acquired_frame,
    kind: mln_acquired_frame_texture_kind,
    out_texture: *mut mln_acquired_frame_texture,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(out_texture), {
        // SAFETY: the caller's contract.
        unsafe { abi::check_out_size(out_texture) }?;
        #[cfg(not(has_acquired_frames))]
        {
            let _ = kind;
            Err(invalid_frame(frame))
        }
        #[cfg(has_acquired_frames)]
        {
            if !(MLN_ACQUIRED_FRAME_TEXTURE_KIND_METAL..=MLN_ACQUIRED_FRAME_TEXTURE_KIND_OPAQUE_FD).contains(&kind) {
                return Err(Error::invalid_argument("kind is invalid"));
            }
            let data = with_live_frame(frame, |object, acquired| texture_data(object, frame_texture(acquired)?, kind))?;
            let texture =
                mln_acquired_frame_texture { size: size_of::<mln_acquired_frame_texture>() as u32, kind, data };
            // SAFETY: the caller's contract.
            unsafe { abi::write_sized(out_texture, &texture) }
        }
    })
}

/// The texture of `kind` that `texture`, of the frame `object`, has.
#[cfg(has_acquired_frames)]
fn texture_data(
    object: &FrameObject,
    texture: &FrameTexture,
    kind: mln_acquired_frame_texture_kind,
) -> Result<mln_acquired_frame_texture_data, Error> {
    #[cfg(has_exported_rings)]
    let exported = || match &texture.kind {
        FrameTextureKind::Exported(image) => Ok(image),
        _ => Err(unsupported("the frame's texture isn't of an exported ring")),
    };
    // Zeros past the variant, so that no stale bytes reach the caller.
    // SAFETY: zeros are a valid value of each variant.
    let mut data: mln_acquired_frame_texture_data = unsafe { core::mem::zeroed() };
    match kind {
        #[cfg(backend_metal)]
        MLN_ACQUIRED_FRAME_TEXTURE_KIND_METAL => {
            let Some(&FrameTextureKind::Metal { texture: object, device, pixel_format }) = texture.native_kind() else {
                return Err(different_backend());
            };
            let (depth_texture, depth_pixel_format) = match &texture.depth {
                Some(FrameDepth { texture: NativeTexture::Metal { texture, pixel_format }, .. }) => {
                    (*texture as usize as *mut c_void, *pixel_format)
                }
                _ => (core::ptr::null_mut(), 0),
            };
            data.metal = mln_metal_texture_frame {
                texture: object as usize as *mut c_void,
                device: device as usize as *mut c_void,
                pixel_format,
                depth_texture,
                depth_pixel_format,
            };
        }
        #[cfg(backend_vulkan)]
        MLN_ACQUIRED_FRAME_TEXTURE_KIND_VULKAN => {
            let Some(&FrameTextureKind::Vulkan { image, view, device, format, layout }) = texture.native_kind() else {
                return Err(different_backend());
            };
            let (depth_image, depth_image_view, depth_format, depth_layout) = match &texture.depth {
                Some(FrameDepth { texture: NativeTexture::Vulkan { image, view, format, layout }, .. }) => {
                    (*image, *view, *format as u32, *layout as u32)
                }
                _ => (0, 0, 0, 0),
            };
            data.vulkan = mln_vulkan_texture_frame {
                image,
                image_view: view,
                device: device as *mut c_void,
                format: format as u32,
                layout: layout as u32,
                depth_image,
                depth_image_view,
                depth_format,
                depth_layout,
            };
        }
        #[cfg(backend_gl)]
        MLN_ACQUIRED_FRAME_TEXTURE_KIND_OPEN_GL => {
            let Some(&FrameTextureKind::OpenGl { texture: name, target }) = texture.native_kind() else {
                return Err(different_backend());
            };
            let (depth_texture, depth_internal_format) = match &texture.depth {
                Some(FrameDepth { texture: NativeTexture::OpenGl { texture, internal_format, .. }, .. }) => {
                    (*texture, *internal_format)
                }
                _ => (0, 0),
            };
            data.open_gl = mln_open_gl_texture_frame { texture: name, target, depth_texture, depth_internal_format };
        }
        #[cfg(backend_webgl)]
        MLN_ACQUIRED_FRAME_TEXTURE_KIND_WEB_GL => {
            let (Some(&FrameTextureKind::WebGl { target, .. }), Some(textures)) =
                (texture.native_kind(), &object.web_gl_textures)
            else {
                return Err(different_backend());
            };
            data.web_gl = mln_web_gl_texture_frame {
                texture: textures.color.handle(),
                target,
                depth_texture: textures.depth.as_ref().map_or(0, crate::web::OwnedWebObject::handle),
            };
        }
        #[cfg(backend_d3d12)]
        MLN_ACQUIRED_FRAME_TEXTURE_KIND_D3D12 => {
            let Some(&FrameTextureKind::D3d12 { resource, device, format, state }) = texture.native_kind() else {
                return Err(different_backend());
            };
            let (depth_resource, depth_format, depth_state) = match &texture.depth {
                Some(FrameDepth { texture: NativeTexture::D3d12 { resource, format, state }, .. }) => {
                    (*resource as usize as *mut c_void, *format, *state)
                }
                _ => (core::ptr::null_mut(), 0, 0),
            };
            data.d3d12 = mln_d3d12_texture_frame {
                resource: resource as usize as *mut c_void,
                device: device as usize as *mut c_void,
                format,
                state,
                depth_resource,
                depth_format,
                depth_state,
            };
        }
        #[cfg(has_exported_rings)]
        MLN_ACQUIRED_FRAME_TEXTURE_KIND_IO_SURFACE => {
            let &ExportedImage::IoSurface { surface } = exported()? else {
                return Err(other_export());
            };
            data.io_surface = mln_io_surface_frame { surface: surface as usize as *mut c_void };
        }
        #[cfg(has_exported_rings)]
        MLN_ACQUIRED_FRAME_TEXTURE_KIND_DMA_BUF => {
            let ExportedImage::DmaBuf { fourcc, modifier, planes: listed } = exported()? else {
                return Err(other_export());
            };
            data.dma_buf = mln_dma_buf_frame {
                fourcc: *fourcc,
                modifier: *modifier,
                planes: object.dma_buf_planes.as_ptr(),
                plane_count: listed.len(),
            };
        }
        #[cfg(has_exported_rings)]
        MLN_ACQUIRED_FRAME_TEXTURE_KIND_ANDROID_HARDWARE_BUFFER => {
            let &ExportedImage::AndroidHardwareBuffer { buffer } = exported()? else {
                return Err(other_export());
            };
            data.android_hardware_buffer = mln_android_hardware_buffer_frame { buffer: buffer as usize as *mut c_void };
        }
        #[cfg(has_exported_rings)]
        MLN_ACQUIRED_FRAME_TEXTURE_KIND_DXGI_SHARED_TEXTURE => {
            let ExportedImage::DxgiSharedTexture { handle, format } = exported()? else {
                return Err(other_export());
            };
            data.dxgi_shared_texture =
                mln_dxgi_shared_texture_frame { format: *format, handle: handle.as_raw() as usize as *mut c_void };
        }
        #[cfg(has_exported_rings)]
        MLN_ACQUIRED_FRAME_TEXTURE_KIND_OPAQUE_FD => {
            let ExportedImage::OpaqueFd { fd, allocation_size, dedicated, format } = exported()? else {
                return Err(other_export());
            };
            let (depth_fd, depth_allocation_size, depth_dedicated, depth_format) = match &texture.depth {
                Some(FrameDepth {
                    export: Some(ExportedImage::OpaqueFd { fd, allocation_size, dedicated, format }),
                    ..
                }) => (fd.as_raw(), *allocation_size, *dedicated, *format),
                _ => (-1, 0, false, 0),
            };
            data.opaque_fd = mln_opaque_fd_frame {
                fd: fd.as_raw(),
                allocation_size: *allocation_size,
                dedicated: *dedicated,
                format: *format,
                depth_fd,
                depth_allocation_size,
                depth_dedicated,
                depth_format,
            };
        }
        MLN_ACQUIRED_FRAME_TEXTURE_KIND_METAL..=MLN_ACQUIRED_FRAME_TEXTURE_KIND_D3D12 => {
            return Err(different_backend());
        }
        #[cfg(not(has_exported_rings))]
        MLN_ACQUIRED_FRAME_TEXTURE_KIND_IO_SURFACE..=MLN_ACQUIRED_FRAME_TEXTURE_KIND_OPAQUE_FD => {
            return Err(unsupported("the frame's texture isn't of an exported ring"));
        }
        _ => return Err(Error::invalid_argument("kind is invalid")),
    }
    Ok(data)
}

#[cfg(test)]
#[cfg(all(unix, has_acquired_frames))]
mod tests {
    use std::os::fd::{IntoRawFd as _, OwnedFd};

    use super::*;

    fn sync_file(handle: u64) -> GpuSync {
        GpuSync { kind: SyncKind::SyncFd, handle, value: 0 }
    }

    #[test]
    fn a_sync_file_of_minus_one_is_a_finished_read() {
        // -1, widened with and without its sign.
        for handle in [u64::MAX, u64::from(u32::MAX)] {
            assert_eq!(GpuSync::of(SyncKind::CpuComplete), consumer_kind(sync_file(handle)).unwrap());
        }
        // Another negative value, or one that is no `int`.
        for handle in [(-2i64) as u64, 0x8000_0000, u64::from(u32::MAX) - 1, 1 << 40] {
            assert!(consumer_kind(sync_file(handle)).is_err(), "{handle:#x}");
        }
        let (reader, _writer) = std::io::pipe().unwrap();
        let fd = OwnedFd::from(reader).into_raw_fd();
        let sync = consumer_kind(sync_file(fd as u64)).unwrap();
        assert_eq!(sync_file(fd as u64), sync);
        // SAFETY: the descriptor is the test's to hand over.
        let consumer = unsafe { consumer_sync(sync) };
        assert_eq!(Some(fd), consumer.sync_file.as_ref().map(std::os::fd::AsRawFd::as_raw_fd));
    }
}

#[cfg(test)]
#[cfg(windows)]
mod windows_tests {
    use super::*;
    use crate::generated::types::{
        MLN_FRAME_DEMAND_FORCE, MLN_GPU_DEVICE_OPTION_BACKEND, MLN_GPU_EXPORT_KIND_DXGI_SHARED_HANDLE,
        MLN_GPU_EXPORT_KIND_FLAG_DXGI_SHARED_HANDLE, MLN_GPU_EXPORT_KIND_FLAG_OPAQUE_FD, MLN_GPU_SYNC_CPU_COMPLETE,
        MLN_RENDER_BACKEND_VULKAN, MLN_RENDER_RESULT_RENDERED, MLN_RENDER_TARGET_KIND_EXPORTED_RING, MLN_STATUS_OK,
        MLN_STATUS_UNSUPPORTED, mln_exported_ring_target, mln_gpu_device_capabilities, mln_gpu_device_options,
        mln_logical_size, mln_render_capabilities, mln_render_target, mln_render_target_data,
    };
    use crate::gpu_device::{mln_gpu_device_create, mln_gpu_device_get_capabilities};
    use crate::map::mln_map_set_style;
    use crate::map::tests::{create_map, options, release_map, style_text};
    use crate::render_session::mln_map_get_render_capabilities;
    use crate::render_session::tests::{attach_options, demand, sized, wait_for_result};
    use crate::render_target::mln_map_attach_target;
    use crate::runtime::tests::{Waiter, create, release};

    const NO_DIAGNOSTIC: *mut mln_diagnostic = core::ptr::null_mut();

    // An exported ring on a Vulkan device that shares D3D11 textures hands
    // each frame's texture over through the DXGI getter alone.
    #[test]
    fn a_dxgi_ring_frame_has_its_shared_texture() {
        let mut device_options = sized::<mln_gpu_device_options>();
        device_options.fields = MLN_GPU_DEVICE_OPTION_BACKEND;
        device_options.backend = MLN_RENDER_BACKEND_VULKAN;
        let mut device = 0;
        // SAFETY: local arguments.
        if unsafe { mln_gpu_device_create(&raw const device_options, &raw mut device, NO_DIAGNOSTIC) } != MLN_STATUS_OK
        {
            eprintln!("skipped: no Vulkan device");
            return;
        }
        let mut capabilities = sized::<mln_gpu_device_capabilities>();
        // SAFETY: local arguments.
        unsafe { mln_gpu_device_get_capabilities(device, &raw mut capabilities, NO_DIAGNOSTIC) };
        if capabilities.export_kinds & MLN_GPU_EXPORT_KIND_FLAG_DXGI_SHARED_HANDLE == 0 {
            crate::base::tests::dispose(device);
            eprintln!("skipped: the Vulkan device shares no D3D11 textures");
            return;
        }

        let runtime = create();
        let map = create_map(runtime, &options(1.0));
        let styled = Waiter::new();
        let style = r#"{"version":8,"sources":{},"layers":[{"id":"bg","type":"background","paint":{"background-color":"red"}}]}"#;
        // SAFETY: local arguments.
        unsafe { mln_map_set_style(map, &style_text(style), &raw const styled.descriptor, NO_DIAGNOSTIC) };
        assert_eq!(styled.status(), MLN_STATUS_OK);
        let ring = mln_exported_ring_target {
            logical_size: mln_logical_size { width: 32, height: 16 },
            texture_count: 3,
            export_kinds: MLN_GPU_EXPORT_KIND_FLAG_DXGI_SHARED_HANDLE | MLN_GPU_EXPORT_KIND_FLAG_OPAQUE_FD,
            dma_buf_formats: core::ptr::null(),
            dma_buf_format_count: 0,
            android_hardware_buffer_usage: 0,
        };
        let target = mln_render_target {
            kind: MLN_RENDER_TARGET_KIND_EXPORTED_RING,
            data: mln_render_target_data { exported_ring: ring },
            ..sized()
        };
        let (attached, attach) = (Waiter::new(), attach_options());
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
        crate::base::tests::dispose(device);
        assert_eq!((status, attached.status()), (MLN_STATUS_OK, MLN_STATUS_OK));
        let mut render_capabilities = sized::<mln_render_capabilities>();
        // SAFETY: local arguments.
        unsafe { mln_map_get_render_capabilities(map, &raw mut render_capabilities, NO_DIAGNOSTIC) };
        assert_eq!(MLN_GPU_EXPORT_KIND_DXGI_SHARED_HANDLE, render_capabilities.export_kind);

        for token in 1..=4 {
            assert_eq!(demand(map, MLN_FRAME_DEMAND_FORCE, token), MLN_STATUS_OK);
            assert_eq!(wait_for_result(map).disposition, MLN_RENDER_RESULT_RENDERED);
            let mut frame = 0;
            // SAFETY: local outputs.
            assert_eq!(unsafe { mln_map_acquire_frame(map, &raw mut frame, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
            let shared = texture_of(frame, MLN_ACQUIRED_FRAME_TEXTURE_KIND_DXGI_SHARED_TEXTURE).unwrap();
            // SAFETY: the variant that the kind names.
            let shared = unsafe { shared.dxgi_shared_texture };
            // DXGI_FORMAT_B8G8R8A8_UNORM.
            assert_eq!(shared.format, 87);
            assert!(!shared.handle.is_null());
            let info = frame_info(frame);
            assert_eq!((info.width, info.height), (32, 16));
            assert!(info.slot < 3);
            assert_eq!(
                texture_of(frame, MLN_ACQUIRED_FRAME_TEXTURE_KIND_OPAQUE_FD).err(),
                Some(MLN_STATUS_UNSUPPORTED)
            );
            let done = mln_gpu_sync { kind: MLN_GPU_SYNC_CPU_COMPLETE, ..sized() };
            // SAFETY: the live frame, and a local sync.
            assert_eq!(unsafe { mln_acquired_frame_release(frame, &raw const done, NO_DIAGNOSTIC) }, MLN_STATUS_OK);
        }
        release_map(map);
        release(runtime);
    }
}
