//! `texture.h`: reading back the pixels that a map rendered, and
//! engine-allocated dynamic GPU textures (`mln_gpu_texture`).

use core::ffi::c_void;
use std::sync::Arc;

use ::mln_runtime::Device;
#[cfg(backend_vulkan)]
use ::mln_runtime::DmaBufFormat;
#[cfg(backend_d3d12)]
use ::mln_runtime::ExportKind;
#[cfg(any(backend_vulkan, backend_d3d12))]
use ::mln_runtime::ExportedImage;
use mln_style::bitmap::PremultipliedImage;
use mln_style::error::ErrorKind;

use crate::abi::{self, Fields};
use crate::completion::CompletionValue;
use crate::error::Error;
use crate::generated::abi::KNOWN_GPU_TEXTURE_OPTION_FIELDS;
#[cfg(any(backend_metal, backend_vulkan, backend_d3d12, backend_gl, backend_webgl, backend_webgpu))]
use crate::generated::types;
#[cfg(backend_vulkan)]
use crate::generated::types::{
    MLN_GPU_TEXTURE_EXPORT_KIND_ANDROID_HARDWARE_BUFFER, MLN_GPU_TEXTURE_EXPORT_KIND_DMA_BUF,
    MLN_GPU_TEXTURE_EXPORT_KIND_OPAQUE_FD, mln_dma_buf_plane,
};
use crate::generated::types::{
    MLN_GPU_TEXTURE_EXPORT_KIND_DXGI_SHARED_HANDLE, MLN_GPU_TEXTURE_EXPORT_KIND_IO_SURFACE,
    MLN_GPU_TEXTURE_EXPORT_KIND_NONE, MLN_GPU_TEXTURE_KIND_DXGI_SHARED_TEXTURE, MLN_GPU_TEXTURE_KIND_METAL,
    MLN_GPU_TEXTURE_OPTION_EXPORT, mln_buffer_view, mln_completion, mln_diagnostic, mln_gpu_device, mln_gpu_texture,
    mln_gpu_texture_data, mln_gpu_texture_info, mln_gpu_texture_kind, mln_gpu_texture_options, mln_map, mln_status,
    mln_texture_image_info, mln_texture_readback_result,
};
use crate::handles::{self, HandleKind, HandleTable};
use crate::{gpu_device, map};

// MARK: - Readback

/// The pixels of a readback, which its result lends.
struct Readback(PremultipliedImage);

impl CompletionValue for Readback {
    type Item = mln_texture_readback_result;

    fn lend<R>(&self, f: impl FnOnce(&[mln_texture_readback_result]) -> R) -> R {
        let image = &self.0;
        let result = mln_texture_readback_result {
            data: mln_buffer_view { data: image.data.as_ptr().cast(), size: image.data.len() },
            info: mln_texture_image_info {
                width: image.size.width,
                height: image.size.height,
                stride: image.size.width * PremultipliedImage::CHANNELS as u32,
                byte_length: image.data.len(),
            },
        };
        f(&[result])
    }
}

/// `mln_map_read_texture()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_read_texture(
    map: mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        unsafe { map::query(map, completion, ::mln_runtime::Map::read_texture, Readback) }
    })
}

// MARK: - Dynamic GPU textures

#[cfg(backend_metal)]
pub(crate) struct SendIoSurface(
    pub(crate) mln_mtl::objc2_core_foundation::CFRetained<mln_mtl::objc2_io_surface::IOSurfaceRef>,
);

#[cfg(backend_metal)]
// SAFETY: `IOSurfaceRef` is thread-safe to retain, share, and release across threads.
unsafe impl Send for SendIoSurface {}
#[cfg(backend_metal)]
// SAFETY: read-only access to the `IOSurfaceRef` handle.
unsafe impl Sync for SendIoSurface {}

/// An engine-allocated writable RGBA8 2D GPU texture (`mln_gpu_texture`).
pub(crate) struct GpuTextureObject {
    pub(crate) inner: GpuTextureInner,
    #[cfg(backend_vulkan)]
    dma_buf_planes: Vec<mln_dma_buf_plane>,
}

pub(crate) enum GpuTextureInner {
    #[cfg(backend_metal)]
    Metal { image: mln_mtl::MetalImage, surface: Option<SendIoSurface> },
    #[cfg(backend_vulkan)]
    Vulkan(mln_vulkan::AllocatedImage),
    #[cfg(backend_d3d12)]
    D3d12(mln_d3d12::AllocatedImage),
    #[cfg(backend_gl)]
    Gl(mln_gl::AllocatedTexture),
    #[cfg(backend_webgl)]
    WebGl { texture: mln_gl::AllocatedWebTexture, web_object: crate::web::OwnedWebObject },
    #[cfg(backend_webgpu)]
    WebGpu { device: mln_webgpu::Device, image: mln_webgpu::WebGpuImage, web_object: crate::web::OwnedWebObject },
}

static TEXTURES: HandleTable<GpuTextureObject> = HandleTable::new(HandleKind::GpuTexture);

pub(crate) fn resolve(texture: mln_gpu_texture) -> Result<Arc<GpuTextureObject>, Error> {
    TEXTURES.get(texture)
}

pub(crate) fn dispose(texture: mln_gpu_texture) -> Result<(), Error> {
    TEXTURES.retire(texture).map(drop)
}

enum TextureExport {
    None,
    #[cfg(backend_metal)]
    IoSurface,
    #[cfg(backend_vulkan)]
    AndroidHardwareBuffer {
        usage: u64,
    },
    #[cfg(backend_vulkan)]
    DmaBuf {
        formats: Vec<DmaBufFormat>,
    },
    #[cfg(backend_vulkan)]
    OpaqueFd,
    #[cfg(backend_d3d12)]
    DxgiSharedHandle,
}

/// Parses `mln_gpu_texture_options`.
///
/// # Safety
///
/// `options` is null or points to a readable struct of the size it declares,
/// whose array pointers follow the header's contract.
unsafe fn parse_options(options: *const mln_gpu_texture_options) -> Result<TextureExport, Error> {
    if options.is_null() {
        return Ok(TextureExport::None);
    }
    // SAFETY: non-null, and the caller's contract.
    let raw = unsafe { abi::read_sized(options) }?;
    let fields = Fields::new(raw.fields, KNOWN_GPU_TEXTURE_OPTION_FIELDS, "mln_gpu_texture_options.fields")?;
    let Some(export_mode) = fields.get(MLN_GPU_TEXTURE_OPTION_EXPORT, raw.export_mode) else {
        return Ok(TextureExport::None);
    };
    match export_mode.kind {
        MLN_GPU_TEXTURE_EXPORT_KIND_NONE => Ok(TextureExport::None),
        #[cfg(backend_metal)]
        MLN_GPU_TEXTURE_EXPORT_KIND_IO_SURFACE => Ok(TextureExport::IoSurface),
        #[cfg(backend_vulkan)]
        MLN_GPU_TEXTURE_EXPORT_KIND_ANDROID_HARDWARE_BUFFER => {
            // SAFETY: `kind == ANDROID_HARDWARE_BUFFER`.
            let usage = unsafe { export_mode.data.android_hardware_buffer.usage };
            Ok(TextureExport::AndroidHardwareBuffer { usage })
        }
        #[cfg(backend_vulkan)]
        MLN_GPU_TEXTURE_EXPORT_KIND_DMA_BUF => {
            // SAFETY: `kind == DMA_BUF`.
            let dma = unsafe { export_mode.data.dma_buf };
            let formats = if dma.format_count == 0 {
                Vec::new()
            } else if dma.formats.is_null() {
                return Err(Error::invalid_argument(
                    "mln_gpu_texture_dma_buf_export.formats must not be null when format_count is nonzero",
                ));
            } else {
                // SAFETY: caller's contract on the formats array.
                let slice = unsafe { core::slice::from_raw_parts(dma.formats, dma.format_count) };
                slice.iter().map(|f| DmaBufFormat { fourcc: f.fourcc, modifier: f.modifier }).collect()
            };
            Ok(TextureExport::DmaBuf { formats })
        }
        #[cfg(backend_vulkan)]
        MLN_GPU_TEXTURE_EXPORT_KIND_OPAQUE_FD => Ok(TextureExport::OpaqueFd),
        #[cfg(backend_d3d12)]
        MLN_GPU_TEXTURE_EXPORT_KIND_DXGI_SHARED_HANDLE => Ok(TextureExport::DxgiSharedHandle),
        MLN_GPU_TEXTURE_EXPORT_KIND_IO_SURFACE..=MLN_GPU_TEXTURE_EXPORT_KIND_DXGI_SHARED_HANDLE => {
            Err(Error::new(ErrorKind::Unsupported, "this texture export kind is not supported by this build"))
        }
        _ => Err(Error::invalid_argument("mln_gpu_texture_options.export_mode.kind is invalid")),
    }
}

fn allocate_on_device(device: &Device, size: mln_gfx::Size, export: TextureExport) -> Result<GpuTextureObject, Error> {
    match device {
        #[cfg(backend_metal)]
        Device::Metal(metal) => {
            let (image, surface) = match export {
                TextureExport::None => {
                    (mln_mtl::MetalImage::allocate(metal.device(), size).map_err(crate::error::from_gfx)?, None)
                }
                TextureExport::IoSurface => {
                    let (image, surface) = mln_mtl::MetalImage::allocate_iosurface(metal.device(), size)
                        .map_err(crate::error::from_gfx)?;
                    (image, Some(SendIoSurface(surface)))
                }
                #[cfg(any(backend_vulkan, backend_d3d12))]
                _ => {
                    return Err(Error::new(
                        ErrorKind::Unsupported,
                        "Metal dynamic textures only support MLN_GPU_TEXTURE_EXPORT_KIND_IO_SURFACE",
                    ));
                }
            };
            Ok(GpuTextureObject {
                inner: GpuTextureInner::Metal { image, surface },
                #[cfg(backend_vulkan)]
                dma_buf_planes: Vec::new(),
            })
        }
        #[cfg(backend_vulkan)]
        Device::Vulkan(vulkan) => {
            let vk_export = match &export {
                TextureExport::None => None,
                TextureExport::OpaqueFd => Some(mln_vulkan::VulkanExport::OpaqueFd),
                TextureExport::DmaBuf { formats } => Some(mln_vulkan::VulkanExport::DmaBuf(formats)),
                TextureExport::AndroidHardwareBuffer { usage } => {
                    Some(mln_vulkan::VulkanExport::AndroidHardwareBuffer { usage: *usage })
                }
                #[cfg(any(backend_metal, backend_d3d12))]
                _ => {
                    return Err(Error::new(
                        ErrorKind::Unsupported,
                        "Vulkan dynamic textures do not support this export kind",
                    ));
                }
            };
            let allocated =
                mln_vulkan::AllocatedImage::allocate(vulkan, size, vk_export).map_err(crate::error::from_gfx)?;
            let dma_buf_planes = match allocated.export() {
                Some(ExportedImage::DmaBuf { planes, .. }) => planes
                    .iter()
                    .map(|p| mln_dma_buf_plane { fd: p.fd.as_raw(), offset: p.offset, stride: p.stride })
                    .collect(),
                _ => Vec::new(),
            };
            Ok(GpuTextureObject { inner: GpuTextureInner::Vulkan(allocated), dma_buf_planes })
        }
        #[cfg(backend_d3d12)]
        Device::D3d12(d3d12) => {
            let d3d_export = match export {
                TextureExport::None => None,
                TextureExport::DxgiSharedHandle => Some(ExportKind::DxgiSharedHandle),
                #[cfg(any(backend_metal, backend_vulkan))]
                _ => {
                    return Err(Error::new(
                        ErrorKind::Unsupported,
                        "D3D12 dynamic textures only support MLN_GPU_TEXTURE_EXPORT_KIND_DXGI_SHARED_HANDLE",
                    ));
                }
            };
            let allocated =
                mln_d3d12::AllocatedImage::allocate(d3d12, size, d3d_export).map_err(crate::error::from_gfx)?;
            Ok(GpuTextureObject {
                inner: GpuTextureInner::D3d12(allocated),
                #[cfg(backend_vulkan)]
                dma_buf_planes: Vec::new(),
            })
        }
        #[cfg(backend_gl)]
        Device::Gl(gl) => {
            if !matches!(export, TextureExport::None) {
                return Err(Error::new(ErrorKind::Unsupported, "OpenGL dynamic textures do not support export"));
            }
            let allocated = gl.allocate_texture(size).map_err(crate::error::from_gfx)?;
            Ok(GpuTextureObject {
                inner: GpuTextureInner::Gl(allocated),
                #[cfg(backend_vulkan)]
                dma_buf_planes: Vec::new(),
            })
        }
        #[cfg(backend_webgl)]
        Device::WebGl { wrapped, .. } => {
            let TextureExport::None = export;
            let Some(webgl) = wrapped else {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "WebGL dynamic texture allocation requires a wrapped WebGL2 context",
                ));
            };
            let texture = webgl.allocate_texture(size).map_err(crate::error::from_gfx)?;
            let web_object = crate::web::OwnedWebObject::new(texture.texture().raw().clone().into());
            Ok(GpuTextureObject { inner: GpuTextureInner::WebGl { texture, web_object } })
        }
        #[cfg(backend_webgpu)]
        Device::WebGpu(webgpu) => {
            let TextureExport::None = export;
            let image = mln_webgpu::WebGpuImage::allocate(webgpu, size).map_err(crate::error::from_gfx)?;
            let web_object = crate::web::OwnedWebObject::new(image.texture());
            Ok(GpuTextureObject { inner: GpuTextureInner::WebGpu { device: webgpu.clone(), image, web_object } })
        }
        _ => {
            let _ = (size, export);
            Err(Error::new(ErrorKind::Unsupported, "this GPU device does not support dynamic texture allocation"))
        }
    }
}

/// `mln_gpu_texture_create()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_gpu_texture_create(
    device: mln_gpu_device,
    width: u32,
    height: u32,
    options: *const mln_gpu_texture_options,
    out_texture: *mut mln_gpu_texture,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let export = unsafe { parse_options(options) }?;
        // SAFETY: the caller's contract.
        let out_texture = unsafe { handles::out_handle(out_texture, "out_texture") }?;
        let device = gpu_device::get(device)?;
        if width == 0 || height == 0 {
            return Err(Error::invalid_argument("texture dimensions must be positive"));
        }
        let object = allocate_on_device(&device, mln_gfx::Size::new(width, height), export)?;
        *out_texture = TEXTURES.insert(Arc::new(object))?;
        Ok(())
    })
}

fn unsupported_kind() -> Error {
    Error::new(ErrorKind::Unsupported, "the texture has no backing of this kind")
}

#[cfg(not(any(backend_metal, backend_vulkan, backend_d3d12, backend_gl, backend_webgl, backend_webgpu)))]
fn texture_info_data(_object: &GpuTextureObject, _kind: mln_gpu_texture_kind) -> Result<mln_gpu_texture_data, Error> {
    Err(unsupported_kind())
}

#[cfg(any(backend_metal, backend_vulkan, backend_d3d12, backend_gl, backend_webgl, backend_webgpu))]
fn texture_info_data(object: &GpuTextureObject, kind: mln_gpu_texture_kind) -> Result<mln_gpu_texture_data, Error> {
    // SAFETY: zeros are a valid value of each union variant.
    let mut data: mln_gpu_texture_data = unsafe { core::mem::zeroed() };
    match (&object.inner, kind) {
        #[cfg(backend_metal)]
        (GpuTextureInner::Metal { image, .. }, MLN_GPU_TEXTURE_KIND_METAL) => {
            data.metal =
                types::mln_metal_gpu_texture { texture: core::ptr::from_ref(image.texture()).cast_mut().cast() };
            Ok(data)
        }
        #[cfg(backend_metal)]
        (GpuTextureInner::Metal { surface: Some(surface), .. }, types::MLN_GPU_TEXTURE_KIND_IO_SURFACE) => {
            use mln_mtl::objc2_core_foundation::CFRetained;
            data.io_surface = types::mln_io_surface_frame { surface: CFRetained::as_ptr(&surface.0).as_ptr().cast() };
            Ok(data)
        }
        #[cfg(backend_vulkan)]
        (GpuTextureInner::Vulkan(allocated), types::MLN_GPU_TEXTURE_KIND_VULKAN) => {
            use mln_vulkan::ash::vk::{self, Handle as _};
            data.vulkan = types::mln_vulkan_gpu_texture {
                image: allocated.image().as_raw(),
                image_view: allocated.image_view().as_raw(),
                format: vk::Format::R8G8B8A8_UNORM.as_raw() as u32,
                initial_layout: mln_vulkan::AllocatedImage::INITIAL_LAYOUT.as_raw() as u32,
            };
            Ok(data)
        }
        #[cfg(backend_vulkan)]
        (GpuTextureInner::Vulkan(allocated), types::MLN_GPU_TEXTURE_KIND_DMA_BUF) => {
            let Some(ExportedImage::DmaBuf { fourcc, modifier, planes }) = allocated.export() else {
                return Err(unsupported_kind());
            };
            data.dma_buf = types::mln_dma_buf_frame {
                fourcc: *fourcc,
                modifier: *modifier,
                planes: object.dma_buf_planes.as_ptr(),
                plane_count: planes.len(),
            };
            Ok(data)
        }
        #[cfg(backend_vulkan)]
        (GpuTextureInner::Vulkan(allocated), types::MLN_GPU_TEXTURE_KIND_ANDROID_HARDWARE_BUFFER) => {
            let Some(&ExportedImage::AndroidHardwareBuffer { buffer }) = allocated.export() else {
                return Err(unsupported_kind());
            };
            data.android_hardware_buffer =
                types::mln_android_hardware_buffer_frame { buffer: buffer as usize as *mut c_void };
            Ok(data)
        }
        #[cfg(backend_vulkan)]
        (GpuTextureInner::Vulkan(allocated), types::MLN_GPU_TEXTURE_KIND_OPAQUE_FD) => {
            let Some(ExportedImage::OpaqueFd { fd, allocation_size, dedicated, format }) = allocated.export() else {
                return Err(unsupported_kind());
            };
            data.opaque_fd = types::mln_opaque_fd_gpu_texture {
                fd: fd.as_raw(),
                allocation_size: *allocation_size,
                dedicated: *dedicated,
                format: *format,
            };
            Ok(data)
        }
        #[cfg(backend_d3d12)]
        (GpuTextureInner::D3d12(allocated), types::MLN_GPU_TEXTURE_KIND_D3D12) => {
            use mln_d3d12::windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COMMON;
            use mln_d3d12::windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
            use mln_d3d12::windows::core::Interface as _;
            data.d3d12 = types::mln_d3d12_gpu_texture {
                resource: allocated.resource().as_raw(),
                format: DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32,
                initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
            };
            Ok(data)
        }
        #[cfg(backend_d3d12)]
        (GpuTextureInner::D3d12(allocated), MLN_GPU_TEXTURE_KIND_DXGI_SHARED_TEXTURE) => {
            let Some(ExportedImage::DxgiSharedTexture { handle, format }) = allocated.export() else {
                return Err(unsupported_kind());
            };
            data.dxgi_shared_texture = types::mln_dxgi_shared_texture_frame {
                format: *format,
                handle: handle.as_raw() as usize as *mut c_void,
            };
            Ok(data)
        }
        #[cfg(backend_gl)]
        (GpuTextureInner::Gl(allocated), types::MLN_GPU_TEXTURE_KIND_OPEN_GL) => {
            data.open_gl = types::mln_open_gl_gpu_texture { texture: allocated.texture().get() };
            Ok(data)
        }
        #[cfg(backend_webgl)]
        (GpuTextureInner::WebGl { web_object, .. }, types::MLN_GPU_TEXTURE_KIND_WEB_GL) => {
            data.web_gl = types::mln_web_gl_gpu_texture { texture: web_object.handle() };
            Ok(data)
        }
        #[cfg(backend_webgpu)]
        (GpuTextureInner::WebGpu { web_object, .. }, types::MLN_GPU_TEXTURE_KIND_WEB_GPU) => {
            data.web_gpu = types::mln_web_gpu_gpu_texture { texture: web_object.handle() };
            Ok(data)
        }
        _ => Err(unsupported_kind()),
    }
}

/// `mln_gpu_texture_get_info()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_gpu_texture_get_info(
    texture: mln_gpu_texture,
    kind: mln_gpu_texture_kind,
    out_info: *mut mln_gpu_texture_info,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, non_null(out_info), {
        // SAFETY: the caller's contract.
        unsafe { abi::check_out_size(out_info) }?;
        if !(MLN_GPU_TEXTURE_KIND_METAL..=MLN_GPU_TEXTURE_KIND_DXGI_SHARED_TEXTURE).contains(&kind) {
            return Err(Error::invalid_argument("kind is invalid"));
        }
        let object = TEXTURES.get(texture)?;
        let data = texture_info_data(&object, kind)?;
        let result = mln_gpu_texture_info { size: size_of::<mln_gpu_texture_info>() as u32, kind, data };
        // SAFETY: the caller's contract.
        unsafe { abi::write_sized(out_info, &result) }
    })
}

/// `mln_gpu_texture_view_begin()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_gpu_texture_view_begin(
    texture: mln_gpu_texture,
    out_scope: *mut *mut c_void,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        if out_scope.is_null() {
            return Err(Error::invalid_argument("out_scope must not be null"));
        }
        // The scope holds the texture, and with it its native objects, after
        // a dispose retires the handle.
        let scope = Arc::into_raw(TEXTURES.get(texture)?);
        // SAFETY: non-null, and the caller's contract.
        unsafe { out_scope.write(scope.cast_mut().cast()) };
        Ok(())
    })
}

/// `mln_gpu_texture_view_end()`.
///
/// # Safety
///
/// `scope` is null or a scope that `mln_gpu_texture_view_begin()` gave and
/// no call ended yet.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_gpu_texture_view_end(scope: *mut c_void) {
    if scope.is_null() {
        return;
    }
    crate::export::catch_and_log(|| {
        // SAFETY: the caller's contract: a scope of `view_begin`, ended once.
        drop(unsafe { Arc::from_raw(scope.cast_const().cast::<GpuTextureObject>()) });
    });
}
