//! Host-allocated and engine-allocated Vulkan images published as dynamic
//! style images or image source frames.

use std::any::Any;
#[cfg(unix)]
use std::os::fd::OwnedFd;
use std::sync::Arc;

use ash::vk;
use mln_gfx::gpu::{GpuImage, GpuImageSource};
use mln_gfx::{DmaBufFormat, Error, ExportKind, ExportedImage, Size};

use crate::device::Device;
use crate::exported_target::{self, ExportedMemory};

/// Producer-ready synchronization attached to a [`VulkanImage`].
pub enum VulkanReady {
    /// A Vulkan timeline semaphore value to wait on before copying.
    TimelineSemaphore { semaphore: vk::Semaphore, value: u64 },
    /// A Linux/Android sync file descriptor duplicated and imported before copying.
    #[cfg(unix)]
    SyncFd(OwnedFd),
}

/// Cross-API export mode for [`AllocatedImage::allocate`].
#[derive(Clone, Copy, Debug)]
pub enum VulkanExport<'a> {
    /// Export the image memory as an opaque file descriptor (`VK_KHR_external_memory_fd`).
    OpaqueFd,
    /// Export the image memory as a Linux DMA-BUF matching one of these DRM formats/modifiers.
    DmaBuf(&'a [DmaBufFormat]),
    /// Back the image with an Android `AHardwareBuffer` carrying `usage` bits.
    AndroidHardwareBuffer { usage: u64 },
}

impl VulkanExport<'_> {
    pub(crate) fn kind(&self) -> ExportKind {
        match self {
            Self::OpaqueFd => ExportKind::OpaqueFd,
            Self::DmaBuf(_) => ExportKind::DmaBuf,
            Self::AndroidHardwareBuffer { .. } => ExportKind::AndroidHardwareBuffer,
        }
    }
}

/// A host or engine-allocated 2D RGBA8 Vulkan image held through the last
/// submission that copies it.
pub struct VulkanImage {
    pub(crate) device: vk::Device,
    pub(crate) image: vk::Image,
    pub(crate) size: Size,
    pub(crate) layout: vk::ImageLayout,
    pub(crate) owner: crate::ImageOwner,
    pub(crate) ready: Option<VulkanReady>,
    _owner: Arc<dyn Any + Send + Sync>,
}

// SAFETY: Vulkan handles are opaque identifiers; all GPU reads follow the
// producer's synchronization and only the producer mutates pixels outside use.
unsafe impl Send for VulkanImage {}
// SAFETY: `VulkanImage` is immutable after creation; sync fds are duplicated per copy.
unsafe impl Sync for VulkanImage {}

impl GpuImageSource for VulkanImage {}

impl VulkanImage {
    /// Imports the top level of a host image in `TRANSFER_SRC_OPTIMAL`.
    ///
    /// # Safety
    /// `image` must be a single-sample 2D `R8G8B8A8_UNORM` image of `size`
    /// made on `device` with `TRANSFER_SRC` usage, owned by its graphics queue
    /// family and ready for transfer reads in `TRANSFER_SRC_OPTIMAL` (or the
    /// layout set via [`Self::with_layout`]). Keep the allocation and its
    /// contents intact until `owner` (or the enclosing [`GpuImage`]) drops.
    pub unsafe fn new(device: &Device, image: vk::Image, size: Size, owner: Arc<dyn Any + Send + Sync>) -> Self {
        Self {
            device: device.ash_device().handle(),
            image,
            size,
            layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            owner: crate::ImageOwner::GraphicsQueue,
            ready: None,
            _owner: owner,
        }
    }

    /// Declares the `VkImageLayout` that the host left `image` in before
    /// publication; the copy transitions it to `TRANSFER_SRC_OPTIMAL` and back
    /// when different.
    #[must_use]
    pub fn with_layout(mut self, layout: vk::ImageLayout) -> Self {
        self.layout = layout;
        self
    }

    /// Declares which queue family owns the image on entry and after copy
    /// (`GraphicsQueue`, `External`, or `Foreign`).
    #[must_use]
    pub fn with_image_owner(mut self, owner: crate::ImageOwner) -> Self {
        self.owner = owner;
        self
    }

    /// Waits on a Vulkan timeline semaphore at `value` before copying from
    /// this image.
    ///
    /// # Safety
    /// `semaphore` must be a live timeline `VkSemaphore` on the same
    /// `VkDevice` until the enclosing [`GpuImage`] drops.
    pub unsafe fn wait_timeline_semaphore(&mut self, semaphore: vk::Semaphore, value: u64) {
        self.ready = Some(VulkanReady::TimelineSemaphore { semaphore, value });
    }

    /// Duplicates and waits on a producer sync file descriptor before copying.
    #[cfg(unix)]
    pub fn wait_sync_fd(&mut self, fd: OwnedFd) {
        self.ready = Some(VulkanReady::SyncFd(fd));
    }
}

/// An engine-allocated writable RGBA8 2D Vulkan texture (optionally exported
/// for cross-API sharing), backing `mln_gpu_texture`.
pub struct AllocatedImage {
    size: Size,
    storage: Arc<OwnedVkAllocation>,
}

enum VkAllocation {
    Native { image: vk::Image, view: vk::ImageView, memory: vk::DeviceMemory },
    Exported(Box<ExportedMemory>),
}

struct OwnedVkAllocation {
    backing: VkAllocation,
    /// Kept inside `OwnedVkAllocation` after `backing` so `VkDevice` always
    /// outlives native handles freed in `Drop` and `ExportedMemory`'s `Drop`.
    device: Device,
}

// SAFETY: `OwnedVkAllocation` owns immutable Vulkan handles destroyed on final drop.
unsafe impl Send for OwnedVkAllocation {}
// SAFETY: read-only access to handles after creation.
unsafe impl Sync for OwnedVkAllocation {}

impl Drop for OwnedVkAllocation {
    fn drop(&mut self) {
        if let VkAllocation::Native { image, view, memory } = self.backing {
            let vk_device = self.device.ash_device();
            // SAFETY: these objects belong exclusively to this allocation,
            // `self.device` keeps `VkDevice` alive until after `Drop::drop`
            // returns, and every GPU submission that copied from it holds an
            // Arc clone until its fence completes.
            unsafe {
                if view != vk::ImageView::null() {
                    vk_device.destroy_image_view(view, None);
                }
                if image != vk::Image::null() {
                    vk_device.destroy_image(image, None);
                }
                if memory != vk::DeviceMemory::null() {
                    vk_device.free_memory(memory, None);
                }
            }
        }
    }
}

impl AllocatedImage {
    /// Allocates a renderable, sampleable, copyable `R8G8B8A8_UNORM` 2D image
    /// on `device` in `VK_IMAGE_LAYOUT_UNDEFINED`. When `export` is `Some`,
    /// exports its memory for cross-API sharing.
    pub fn allocate(device: &Device, size: Size, export: Option<VulkanExport<'_>>) -> Result<Self, Error> {
        if size.is_empty() {
            return Err(Error::invalid_argument("Vulkan image dimensions must be positive"));
        }
        // SAFETY: plain physical device query.
        let max_side =
            unsafe { device.shared.instance().get_physical_device_properties(device.shared.physical_device()) }
                .limits
                .max_image_dimension2_d;
        if size.width > max_side || size.height > max_side {
            return Err(Error::invalid_argument("Vulkan image dimensions exceed device limit"));
        }
        let backing = match export {
            None => Self::allocate_native(device, size)?,
            Some(export) => {
                VkAllocation::Exported(Box::new(exported_target::allocate_rgba8_dynamic(device, size, export)?))
            }
        };
        Ok(Self { size, storage: Arc::new(OwnedVkAllocation { backing, device: device.clone() }) })
    }

    fn allocate_native(device: &Device, size: Size) -> Result<VkAllocation, Error> {
        let vk_device = device.ash_device();
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width: size.width, height: size.height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid create info for `vk_device`.
        let image = unsafe { vk_device.create_image(&info, None) }
            .map_err(|e| Error::failed(format!("Creating a Vulkan image failed: {e}")))?;
        let mut owned = OwnedVkAllocation {
            backing: VkAllocation::Native { image, view: vk::ImageView::null(), memory: vk::DeviceMemory::null() },
            device: device.clone(),
        };
        // SAFETY: `image` belongs to `vk_device`.
        let reqs = unsafe { vk_device.get_image_memory_requirements(image) };
        // SAFETY: plain physical device query.
        let types =
            unsafe { device.shared.instance().get_physical_device_memory_properties(device.shared.physical_device()) };
        let mem_type = exported_target::memory_type(reqs.memory_type_bits, &types, false)
            .ok_or_else(|| Error::failed("No Vulkan memory type supports the allocated image"))?;
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_type)
            .push_next(&mut dedicated);
        // SAFETY: valid allocate info.
        let memory = unsafe { vk_device.allocate_memory(&alloc, None) }
            .map_err(|e| Error::failed(format!("Allocating Vulkan image memory failed: {e}")))?;
        if let VkAllocation::Native { memory: slot, .. } = &mut owned.backing {
            *slot = memory;
        }
        // SAFETY: freshly created unbound image and dedicated memory.
        unsafe { vk_device.bind_image_memory(image, memory, 0) }
            .map_err(|e| Error::failed(format!("Binding Vulkan image memory failed: {e}")))?;
        let view = create_rgba_view(vk_device, image)?;
        // Defuse `owned` before returning the completed handles.
        if let VkAllocation::Native { image: i, view: v, memory: m } = &mut owned.backing {
            *i = vk::Image::null();
            *v = vk::ImageView::null();
            *m = vk::DeviceMemory::null();
        }
        Ok(VkAllocation::Native { image, view, memory })
    }

    /// Creates a publishable [`GpuImage`] referencing this allocation, assuming
    /// the producer left it in `layout` (or `GENERAL` when exported).
    #[must_use]
    pub fn as_frame(&self, layout: vk::ImageLayout, ready: Option<VulkanReady>) -> GpuImage {
        let storage: Arc<dyn Any + Send + Sync> = Arc::<OwnedVkAllocation>::clone(&self.storage);
        let owner = match &self.storage.backing {
            VkAllocation::Native { .. } => crate::ImageOwner::GraphicsQueue,
            VkAllocation::Exported(mem) => match mem.export {
                Some(ExportedImage::DmaBuf { .. } | ExportedImage::AndroidHardwareBuffer { .. })
                    if self.storage.device.features().foreign_queue_family =>
                {
                    crate::ImageOwner::Foreign
                }
                _ => crate::ImageOwner::External,
            },
        };
        // SAFETY: `storage` keeps the `VkImage`, its memory, and `VkDevice`
        // alive through the last GPU copy.
        let mut image = unsafe { VulkanImage::new(&self.storage.device, self.image(), self.size, storage) }
            .with_layout(layout)
            .with_image_owner(owner);
        image.ready = ready;
        GpuImage::new(image)
    }

    #[must_use]
    pub fn device(&self) -> &Device {
        &self.storage.device
    }

    #[must_use]
    pub fn size(&self) -> Size {
        self.size
    }

    #[must_use]
    pub fn image(&self) -> vk::Image {
        match &self.storage.backing {
            VkAllocation::Native { image, .. } => *image,
            VkAllocation::Exported(mem) => mem.image,
        }
    }

    #[must_use]
    pub fn image_view(&self) -> vk::ImageView {
        match &self.storage.backing {
            VkAllocation::Native { view, .. } => *view,
            VkAllocation::Exported(mem) => mem.view,
        }
    }

    /// The image's layout immediately after allocation (`VK_IMAGE_LAYOUT_UNDEFINED`).
    pub const INITIAL_LAYOUT: vk::ImageLayout = vk::ImageLayout::UNDEFINED;

    #[must_use]
    pub fn export(&self) -> Option<&ExportedImage> {
        match &self.storage.backing {
            VkAllocation::Native { .. } => None,
            VkAllocation::Exported(mem) => mem.export.as_ref(),
        }
    }
}

fn create_rgba_view(device: &ash::Device, image: vk::Image) -> Result<vk::ImageView, Error> {
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    // SAFETY: `image` is bound to its memory with `R8G8B8A8_UNORM`.
    unsafe { device.create_image_view(&info, None) }
        .map_err(|e| Error::failed(format!("Creating a Vulkan image view failed: {e}")))
}

/// Temporarily imports an Android `AHardwareBuffer*` as a `VkImage` +
/// `VkDeviceMemory` for a single GPU copy submission.
#[cfg(target_os = "android")]
pub(crate) fn import_android_hardware_buffer(
    device: &Device,
    ahb: &mln_gfx::gpu::AndroidHardwareBufferImage,
) -> Result<(vk::Image, vk::DeviceMemory), mln_gfx::gpu::GpuError> {
    use mln_gfx::gpu::GpuError;

    let loader = device
        .shared
        .android_hardware_buffer()
        .ok_or_else(|| GpuError::Unsupported("the Vulkan device imports no Android hardware buffers".into()))?;
    let vk_device = device.ash_device();
    let size = ahb.size();
    let mut external = vk::ExternalMemoryImageCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID);
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D { width: size.width, height: size.height, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .push_next(&mut external);
    // SAFETY: valid external image create info on a device with the extension.
    let image = device
        .note_loss("creating an AHardwareBuffer image", unsafe { vk_device.create_image(&info, None) })
        .map_err(|e| GpuError::Invalid(format!("creating AHardwareBuffer VkImage failed: {e}")))?;

    let mut props = vk::AndroidHardwareBufferPropertiesANDROID::default();
    let ahb_ptr = ahb.buffer() as *mut std::ffi::c_void;
    // SAFETY: `ahb` holds a live `AHardwareBuffer*`.
    if let Err(e) = device.note_loss("reading AHardwareBuffer properties", unsafe {
        loader.get_android_hardware_buffer_properties(ahb_ptr, &mut props)
    }) {
        // SAFETY: freshly created unused image.
        unsafe { vk_device.destroy_image(image, None) };
        return Err(GpuError::Invalid(format!("reading AHardwareBuffer properties failed: {e}")));
    }
    // SAFETY: plain physical device query.
    let types =
        unsafe { device.shared.instance().get_physical_device_memory_properties(device.shared.physical_device()) };
    let Some(mem_type) = exported_target::memory_type(props.memory_type_bits, &types, false) else {
        // SAFETY: freshly created unused image.
        unsafe { vk_device.destroy_image(image, None) };
        return Err(GpuError::Invalid("no Vulkan memory type supports this AHardwareBuffer".into()));
    };
    let mut import = vk::ImportAndroidHardwareBufferInfoANDROID::default().buffer(ahb_ptr);
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let allocate = vk::MemoryAllocateInfo::default()
        .allocation_size(props.allocation_size)
        .memory_type_index(mem_type)
        .push_next(&mut import)
        .push_next(&mut dedicated);
    // SAFETY: valid import info for a live AHardwareBuffer.
    let memory = match device
        .note_loss("importing AHardwareBuffer memory", unsafe { vk_device.allocate_memory(&allocate, None) })
    {
        Ok(mem) => mem,
        Err(e) => {
            // SAFETY: freshly created unused image.
            unsafe { vk_device.destroy_image(image, None) };
            return Err(GpuError::Invalid(format!("importing AHardwareBuffer memory failed: {e}")));
        }
    };
    // SAFETY: binding freshly imported memory to freshly created image.
    if let Err(e) =
        device.note_loss("binding AHardwareBuffer memory", unsafe { vk_device.bind_image_memory(image, memory, 0) })
    {
        // SAFETY: nothing uses either object yet.
        unsafe {
            vk_device.destroy_image(image, None);
            vk_device.free_memory(memory, None);
        }
        return Err(GpuError::Invalid(format!("binding AHardwareBuffer memory failed: {e}")));
    }
    Ok((image, memory))
}
