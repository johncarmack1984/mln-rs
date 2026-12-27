// Video frames in dmabufs as sampled images: each plane becomes a Vulkan image
// laid out by its DRM format modifier, acquired from `VK_QUEUE_FAMILY_FOREIGN_EXT`
// in `GENERAL` layout after waiting on one sync file per distinct backing dmabuf.

use std::os::fd::{AsRawFd as _, IntoRawFd as _, OwnedFd, RawFd};

use ash::vk;
use mln_gfx::Size;
use mln_gfx::export::DRM_FORMAT_MOD_LINEAR;
use mln_gfx::gpu::{GpuError, TextureFormat};
use mln_gfx::video::{DmaBufPlane, DmaBufPlaneFormat, PlaneLayout, validate_dma_buf};

use crate::VulkanGpu;
use crate::device::Device;

/// Planes of one frame share the decoder's fences until the first
/// successful submit. Only pending frames participate in acquire barriers.
struct PendingImport {
    images: Vec<vk::Image>,
    waits: Vec<vk::Semaphore>,
}

#[derive(Default)]
pub(crate) struct VideoSync {
    pending: Vec<PendingImport>,
    pub(crate) releases: Vec<vk::Image>,
}

impl VideoSync {
    pub(crate) fn add(&mut self, planes: &[Plane], waits: Vec<vk::Semaphore>) {
        self.pending.push(PendingImport { images: planes.iter().map(|p| p.image).collect(), waits });
    }

    pub(crate) fn acquires(&self) -> impl Iterator<Item = vk::Image> {
        self.pending.iter().flat_map(|frame| frame.images.iter().copied())
    }

    pub(crate) fn waits(&self) -> impl Iterator<Item = vk::Semaphore> {
        self.pending.iter().flat_map(|frame| frame.waits.iter().copied())
    }

    /// Returns None for an already acquired plane. The final discarded
    /// plane takes its frame's unsubmitted semaphores with it.
    pub(crate) fn discard(&mut self, image: vk::Image) -> Option<Vec<vk::Semaphore>> {
        let index = self.pending.iter().position(|frame| frame.images.contains(&image))?;
        let frame = &mut self.pending[index];
        frame.images.retain(|&i| i != image);
        Some(if frame.images.is_empty() { self.pending.swap_remove(index).waits } else { Vec::new() })
    }
}

fn import_error<'a>(device: &'a Device, what: &'a str) -> impl Fn(vk::Result) -> GpuError + 'a {
    move |error| {
        let _ = device.note_loss(what, Err::<(), _>(error));
        match error {
            vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
                GpuError::OutOfMemory(format!("{what}: {error}"))
            }
            vk::Result::ERROR_DEVICE_LOST => GpuError::Invalid(format!("{what}: {error}")),
            _ => GpuError::Unsupported(format!("{what}: {error}")),
        }
    }
}

const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

fn components(fmt: DmaBufPlaneFormat) -> vk::ComponentMapping {
    let a = if fmt.opaque_alpha { vk::ComponentSwizzle::ONE } else { vk::ComponentSwizzle::IDENTITY };
    vk::ComponentMapping { a, ..vk::ComponentMapping::default() }
}

/// One imported dmabuf plane, destroyed once the GPU no longer reads it.
pub(crate) struct Plane {
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
    pub(crate) format: TextureFormat,
    pub(crate) vk_format: vk::Format,
    pub(crate) size: Size,
}

impl Plane {
    /// Destroys the plane's non-null Vulkan objects.
    ///
    /// # Safety
    /// No work that uses them is pending.
    pub(crate) unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: the caller's contract; null handles are skipped.
        unsafe {
            if self.view != vk::ImageView::null() {
                device.destroy_image_view(self.view, None);
            }
            if self.image != vk::Image::null() {
                device.destroy_image(self.image, None);
            }
            if self.memory != vk::DeviceMemory::null() {
                device.free_memory(self.memory, None);
            }
        }
    }
}

/// Imports `planes` of a dmabuf frame (`fourcc`, `modifier`, `size`) along with
/// one temporary sync-file wait semaphore per distinct backing dmabuf.
pub(crate) fn import(
    gpu: &VulkanGpu,
    fourcc: u32,
    modifier: u64,
    size: Size,
    planes: &[DmaBufPlane],
) -> Result<(PlaneLayout, Vec<Plane>, Vec<vk::Semaphore>), GpuError> {
    let device = gpu.device();
    let features = device.features();
    let (Some(memory_fd), Some(semaphore_fd)) = (
        device
            .shared
            .memory_fd()
            .filter(|_| features.dma_buf && features.foreign_queue_family && features.import_sync_fd),
        device.shared.semaphore_fd(),
    ) else {
        return Err(GpuError::Unsupported("dmabufs on this Vulkan device".to_owned()));
    };
    if modifier == DRM_FORMAT_MOD_INVALID {
        return Err(GpuError::Unsupported("dmabufs of an implicit layout on Vulkan".to_owned()));
    }
    let (layout, formats) = validate_dma_buf(fourcc, modifier, size, planes.len())?;
    let (distinct_fds, shared) = distinct_plane_fds(planes)?;
    if formats.len() > 1 && modifier != DRM_FORMAT_MOD_LINEAR && shared {
        return Err(GpuError::Unsupported(format!("shared-buffer tiled dmabuf with the modifier {modifier:#x}")));
    }

    let vk_device = device.shared.device();
    let mut imported = Vec::with_capacity(formats.len());
    let result = (|| -> Result<Vec<vk::Semaphore>, GpuError> {
        for (plane, &fmt) in planes.iter().zip(formats) {
            imported.push(import_plane(gpu, memory_fd, plane, fmt, modifier, fmt.size(size))?);
        }
        import_sync_semaphores(device, semaphore_fd, &distinct_fds)
    })();
    match result {
        Ok(semaphores) => Ok((layout, imported, semaphores)),
        Err(error) => {
            for plane in &imported {
                // SAFETY: no submission references these planes.
                unsafe { plane.destroy(vk_device) };
            }
            Err(error)
        }
    }
}

/// Deduplicates `planes` by `(st_dev, st_ino)`, returning distinct backing fds
/// and whether any two planes share a backing dmabuf.
fn distinct_plane_fds(planes: &[DmaBufPlane]) -> Result<(Vec<RawFd>, bool), GpuError> {
    let mut seen = Vec::with_capacity(planes.len());
    let mut fds = Vec::with_capacity(planes.len());
    let mut shared = false;
    for plane in planes {
        let fd = plane.fd.as_raw_fd();
        // SAFETY: `libc::stat` is a plain C struct initialized by `fstat`.
        let mut stat: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: `fd` is an open descriptor and `stat` is writable.
        if unsafe { libc::fstat(fd, &raw mut stat) } != 0 {
            return Err(GpuError::Unsupported("identifying a dmabuf plane".to_owned()));
        }
        let id = (stat.st_dev, stat.st_ino);
        if seen.contains(&id) {
            shared = true;
        } else {
            seen.push(id);
            fds.push(fd);
        }
    }
    Ok((fds, shared))
}

/// Imports one temporary `SYNC_FD` wait semaphore per distinct backing dmabuf.
fn import_sync_semaphores(
    device: &Device,
    semaphore_fd: &ash::khr::external_semaphore_fd::Device,
    distinct_fds: &[RawFd],
) -> Result<Vec<vk::Semaphore>, GpuError> {
    let vk_device = device.shared.device();
    let mut semaphores = Vec::with_capacity(distinct_fds.len());
    let result = (|| -> Result<(), GpuError> {
        for &dmabuf_fd in distinct_fds {
            let sync_file = export_sync_file(dmabuf_fd)?;
            // SAFETY: the create info is valid for the device.
            let semaphore = device
                .note_loss("creating a video frame's semaphore", unsafe {
                    vk_device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                })
                .map_err(|error| match error {
                    vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
                        GpuError::OutOfMemory(format!("the video frame's semaphore: {error}"))
                    }
                    _ => GpuError::Invalid(format!("the video frame's semaphore: {error}")),
                })?;
            semaphores.push(semaphore);
            let import = vk::ImportSemaphoreFdInfoKHR::default()
                .semaphore(semaphore)
                .flags(vk::SemaphoreImportFlags::TEMPORARY)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
                .fd(sync_file.as_raw_fd());
            // SAFETY: new unsignaled semaphore; import takes `sync_file` on success.
            unsafe { semaphore_fd.import_semaphore_fd(&import) }
                .map_err(import_error(device, "importing a dmabuf sync file"))?;
            let _ = sync_file.into_raw_fd();
        }
        Ok(())
    })();
    match result {
        Ok(()) => Ok(semaphores),
        Err(error) => {
            for semaphore in semaphores {
                // SAFETY: none of these semaphores were submitted.
                unsafe { vk_device.destroy_semaphore(semaphore, None) };
            }
            Err(error)
        }
    }
}

fn drm_format_modifier_properties(
    device: &Device,
    format: vk::Format,
    modifier: u64,
) -> Option<vk::DrmFormatModifierPropertiesEXT> {
    let (instance, physical) = (device.shared.instance(), device.shared.physical_device());
    let mut list = vk::DrmFormatModifierPropertiesListEXT::default();
    let mut properties = vk::FormatProperties2::default().push_next(&mut list);
    // SAFETY: plain Vulkan 1.1 format query.
    unsafe { instance.get_physical_device_format_properties2(physical, format, &mut properties) };
    let count = list.drm_format_modifier_count as usize;
    if count == 0 {
        return None;
    }
    let mut modifiers = vec![vk::DrmFormatModifierPropertiesEXT::default(); count];
    let mut list = vk::DrmFormatModifierPropertiesListEXT::default().drm_format_modifier_properties(&mut modifiers);
    let mut properties = vk::FormatProperties2::default().push_next(&mut list);
    // SAFETY: as above, into an array of the reported count.
    unsafe { instance.get_physical_device_format_properties2(physical, format, &mut properties) };
    let written = list.drm_format_modifier_count as usize;
    modifiers.truncate(written);
    modifiers.into_iter().find(|entry| entry.drm_format_modifier == modifier)
}

fn import_plane(
    gpu: &VulkanGpu,
    memory_fd: &ash::khr::external_memory_fd::Device,
    dmabuf: &DmaBufPlane,
    fmt: DmaBufPlaneFormat,
    modifier: u64,
    size: Size,
) -> Result<Plane, GpuError> {
    let device = gpu.device();
    let format = gpu.vk_format(fmt.format);
    let (instance, physical, vk_device) =
        (device.shared.instance(), device.shared.physical_device(), device.shared.device());
    let mut out = Plane {
        image: vk::Image::null(),
        memory: vk::DeviceMemory::null(),
        view: vk::ImageView::null(),
        format: fmt.format,
        vk_format: format,
        size,
    };
    let result = (|| -> Result<(), GpuError> {
        let unsupported = |what: &str| {
            GpuError::Unsupported(format!("a {format:?} dmabuf plane with the modifier {modifier:#x}: {what}"))
        };
        let modifier_props = drm_format_modifier_properties(device, format, modifier)
            .ok_or_else(|| unsupported("the device doesn't support this modifier"))?;
        if modifier_props.drm_format_modifier_plane_count != 1 {
            return Err(unsupported("the modifier requires multiple memory planes"));
        }
        let required = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
        if !modifier_props.drm_format_modifier_tiling_features.contains(required) {
            return Err(unsupported("the device doesn't linearly sample it"));
        }
        let usage = vk::ImageUsageFlags::SAMPLED;
        let handle = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
        let mut modifier_info = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
            .drm_format_modifier(modifier)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut external_info = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(handle);
        let format_info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(format)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(usage)
            .push_next(&mut external_info)
            .push_next(&mut modifier_info);
        let mut external = vk::ExternalImageFormatProperties::default();
        let mut properties = vk::ImageFormatProperties2::default().push_next(&mut external);
        // SAFETY: plain query with valid Vulkan structs.
        unsafe { instance.get_physical_device_image_format_properties2(physical, &format_info, &mut properties) }
            .map_err(import_error(device, "querying the dmabuf format"))?;
        if !external
            .external_memory_properties
            .external_memory_features
            .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
        {
            return Err(unsupported("the device doesn't import it"));
        }

        let layouts = [vk::SubresourceLayout {
            offset: u64::from(dmabuf.offset),
            row_pitch: u64::from(dmabuf.stride),
            ..Default::default()
        }];
        let mut explicit = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
            .drm_format_modifier(modifier)
            .plane_layouts(&layouts);
        let mut external_create = vk::ExternalMemoryImageCreateInfo::default().handle_types(handle);
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: size.width, height: size.height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external_create)
            .push_next(&mut explicit);
        // SAFETY: valid create info for a supported format and modifier.
        out.image = unsafe { vk_device.create_image(&image_info, None) }
            .map_err(import_error(device, "creating a dmabuf image"))?;

        let failed = |what: &str| GpuError::Unsupported(format!("importing a dmabuf plane's memory: {what}"));
        let fd = dmabuf.fd.try_clone().map_err(|e| failed(&e.to_string()))?;
        let mut fd_properties = vk::MemoryFdPropertiesKHR::default();
        // SAFETY: `fd` is an open dmabuf.
        unsafe { memory_fd.get_memory_fd_properties(handle, fd.as_raw_fd(), &mut fd_properties) }
            .map_err(import_error(device, "querying dmabuf memory types"))?;
        // SAFETY: `out.image` belongs to `vk_device`.
        let requirements = unsafe { vk_device.get_image_memory_requirements(out.image) };
        let types = requirements.memory_type_bits & fd_properties.memory_type_bits;
        let type_index = (0..32).find(|i| types & (1 << i) != 0).ok_or_else(|| failed("no memory type"))?;
        let mut import = vk::ImportMemoryFdInfoKHR::default().handle_type(handle).fd(fd.as_raw_fd());
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(out.image);
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(type_index)
            .push_next(&mut import)
            .push_next(&mut dedicated);
        // SAFETY: imports `fd` for `out.image` alone; Vulkan takes `fd` on success.
        out.memory = unsafe { vk_device.allocate_memory(&allocate, None) }
            .map_err(import_error(device, "allocating dmabuf memory"))?;
        let _ = fd.into_raw_fd();
        // SAFETY: `out.memory` was imported for `out.image`.
        unsafe { vk_device.bind_image_memory(out.image, out.memory, 0) }
            .map_err(import_error(device, "binding dmabuf memory"))?;

        let view_info = vk::ImageViewCreateInfo::default()
            .image(out.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .components(components(fmt))
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1),
            );
        // SAFETY: `out.image` is bound to `out.memory`.
        out.view = unsafe { vk_device.create_image_view(&view_info, None) }
            .map_err(import_error(device, "creating a dmabuf image view"))?;
        Ok(())
    })();
    if let Err(error) = result {
        // SAFETY: nothing references this partially constructed plane.
        unsafe { out.destroy(vk_device) };
        return Err(error);
    }
    Ok(out)
}

/// Exports the writer fences of a dmabuf fd as a sync file (Linux 6.0+).
#[cfg(target_os = "linux")]
fn export_sync_file(dmabuf_fd: RawFd) -> Result<OwnedFd, GpuError> {
    use std::os::fd::FromRawFd as _;

    #[repr(C)]
    struct ExportSyncFile {
        flags: u32,
        fd: i32,
    }
    // _IOWR('b', 2, struct dma_buf_export_sync_file), DMA_BUF_SYNC_READ = 1.
    const DMA_BUF_IOCTL_EXPORT_SYNC_FILE: libc::c_ulong = 0xc008_6202;
    let mut export = ExportSyncFile { flags: 1, fd: -1 };
    // SAFETY: ioctl reads and writes `dma_buf_export_sync_file`.
    #[cfg_attr(
        target_env = "gnu",
        expect(trivial_numeric_casts, reason = "glibc ioctl takes c_ulong, other libcs take c_int")
    )]
    #[expect(clippy::as_underscore, reason = "ioctl takes c_ulong on glibc and c_int elsewhere")]
    let result = unsafe { libc::ioctl(dmabuf_fd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE as _, &mut export) };
    if result == 0 && export.fd >= 0 {
        // SAFETY: the ioctl returned a new owned sync-file descriptor.
        Ok(unsafe { OwnedFd::from_raw_fd(export.fd) })
    } else {
        Err(GpuError::Unsupported(format!("exporting a dmabuf sync file: {}", std::io::Error::last_os_error())))
    }
}

#[cfg(not(target_os = "linux"))]
fn export_sync_file(_dmabuf_fd: RawFd) -> Result<OwnedFd, GpuError> {
    Err(GpuError::Unsupported("exporting dmabuf sync files on this platform".to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discarding_the_last_plane_removes_only_its_frames_waits() {
        use ash::vk::Handle as _;

        let [y, uv, rgb] = [1, 2, 3].map(vk::Image::from_raw);
        let [first, second] = [1, 2].map(vk::Semaphore::from_raw);
        let mut sync = VideoSync::default();
        sync.pending.push(PendingImport { images: vec![y, uv], waits: vec![first] });
        sync.pending.push(PendingImport { images: vec![rgb], waits: vec![second] });
        assert_eq!(sync.discard(y), Some(vec![]));
        assert_eq!(sync.waits().collect::<Vec<_>>(), [first, second]);
        assert_eq!(sync.discard(uv), Some(vec![first]));
        assert_eq!(sync.acquires().collect::<Vec<_>>(), [rgb]);
        assert_eq!(sync.waits().collect::<Vec<_>>(), [second]);
    }

    #[test]
    fn xrgb_and_xbgr_swizzle_unused_alpha_to_one() {
        for code in [*b"XR24", *b"XB24", *b"AR24", *b"AB24", *b"NV12"] {
            let count = if code == *b"NV12" { 2 } else { 1 };
            let (_, planes) = validate_dma_buf(u32::from_le_bytes(code), 0, Size::new(8, 8), count).unwrap();
            let alpha = if code[0] == b'X' { vk::ComponentSwizzle::ONE } else { vk::ComponentSwizzle::IDENTITY };
            assert!(planes.iter().all(|&plane| components(plane).a == alpha));
        }
    }
}
