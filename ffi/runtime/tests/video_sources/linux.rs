//! Video frames of Linux: an NV12 frame in a dmabuf, drawn from GPU memory
//! by the backends that import dmabufs (Vulkan, OpenGL).
#![expect(unsafe_code, reason = "udmabuf and memfd are system calls")]

use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mln_engine::video::{DmaBufPlane, GpuFrame, OpenRequest, VideoFrame, VideoPixels, VideoPlayer, VideoPlayers};
use mln_gfx::Size;
#[cfg(has_vulkan)]
use mln_runtime::SyncKind;
use mln_runtime::{BackendType, Device, DeviceOptions};
use parking_lot::Mutex;

use super::{Player, assert_quarters, nv12_frame, video_map_on_device};
use crate::support::{device_with, selected_backend};

const DRM_FORMAT_NV12: u32 = u32::from_le_bytes(*b"NV12");
const DRM_FORMAT_MOD_LINEAR: u64 = 0;

#[cfg(has_vulkan)]
fn vulkan_supports_linear_nv12(vk: &mln_vulkan::Device) -> bool {
    use mln_vulkan::ash::vk;
    const REQUIRED: &[&std::ffi::CStr] = &[
        c"VK_KHR_external_memory_fd",
        c"VK_EXT_external_memory_dma_buf",
        c"VK_EXT_image_drm_format_modifier",
        c"VK_EXT_queue_family_foreign",
        c"VK_KHR_external_semaphore_fd",
    ];
    let exts = vk.enabled_extensions();
    if !REQUIRED.iter().all(|&name| exts.iter().any(|ext| ext.as_c_str() == name))
        || !vk.sync_kinds().consumer.contains(SyncKind::SyncFd)
    {
        return false;
    }
    let (instance, physical) = (vk.ash_instance(), vk.raw().physical_device);
    let required = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
    [vk::Format::R8_UNORM, vk::Format::R8G8_UNORM].into_iter().all(|format| {
        let mut list = vk::DrmFormatModifierPropertiesListEXT::default();
        let mut props = vk::FormatProperties2::default().push_next(&mut list);
        // SAFETY: plain Vulkan 1.1 format query on `physical`.
        unsafe { instance.get_physical_device_format_properties2(physical, format, &mut props) };
        let mut mods = vec![vk::DrmFormatModifierPropertiesEXT::default(); list.drm_format_modifier_count as usize];
        if mods.is_empty() {
            return false;
        }
        let mut list = vk::DrmFormatModifierPropertiesListEXT::default().drm_format_modifier_properties(&mut mods);
        let mut props = vk::FormatProperties2::default().push_next(&mut list);
        // SAFETY: as above, into an array of the reported count.
        unsafe { instance.get_physical_device_format_properties2(physical, format, &mut props) };
        let written = (list.drm_format_modifier_count as usize).min(mods.len());
        mods[..written].iter().any(|m| {
            m.drm_format_modifier == DRM_FORMAT_MOD_LINEAR
                && m.drm_format_modifier_plane_count == 1
                && m.drm_format_modifier_tiling_features.contains(required)
        })
    })
}

/// Whether `device` can import linear NV12 DMA-BUF video frames on this backend.
fn supports_dma_buf_import(device: &Device) -> bool {
    match device {
        #[cfg(has_vulkan)]
        Device::Vulkan(vk) => vulkan_supports_linear_nv12(vk),
        #[cfg(has_native_gl)]
        Device::Gl(gl) => gl.supports_dma_buf_import(DRM_FORMAT_NV12, DRM_FORMAT_MOD_LINEAR),
        _ => false,
    }
}

/// Pushes a single DMA-BUF frame and fails the slot immediately if the
/// renderer refuses GPU frames, so a refusal fails fast instead of hanging.
#[derive(Debug)]
struct DmaBufPlayers {
    frame: Mutex<Option<VideoFrame>>,
    refused: Arc<AtomicBool>,
}

impl VideoPlayers for DmaBufPlayers {
    fn open(&self, request: OpenRequest) -> Result<Box<dyn VideoPlayer>, String> {
        let frame = self.frame.lock().take().ok_or_else(|| "no frames left".to_owned())?;
        request.frames.push(frame);
        let refused = Arc::clone(&self.refused);
        request.frames.on_gpu_frames_refused(move |sink| {
            refused.store(true, Ordering::Release);
            sink.fail("DMA-BUF frame refused by renderer");
        });
        Ok(Box::new(Player(Arc::default())))
    }
}

/// `bytes` in a sealed memfd that udmabuf shares, or `None` without udmabuf.
fn udmabuf(bytes: &[u8]) -> Option<OwnedFd> {
    #[repr(C)]
    struct Create {
        memfd: u32,
        flags: u32,
        offset: u64,
        size: u64,
    }
    const UDMABUF_CREATE: libc::Ioctl = 0x4018_7542;
    // SAFETY: plain system calls on descriptors this function owns.
    unsafe {
        let own = |fd| (fd >= 0).then(|| OwnedFd::from_raw_fd(fd));
        let device = own(libc::open(c"/dev/udmabuf".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC))?;
        let memfd = own(libc::memfd_create(c"video-test".as_ptr(), libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC))?;
        let page = libc::sysconf(libc::_SC_PAGESIZE).max(4096) as usize;
        let size = bytes.len().div_ceil(page) * page;
        let mut padded = bytes.to_vec();
        padded.resize(size, 0);
        if libc::write(memfd.as_raw_fd(), padded.as_ptr().cast(), size) != size as isize
            || libc::fcntl(memfd.as_raw_fd(), libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) != 0
        {
            return None;
        }
        let create = Create { memfd: memfd.as_raw_fd() as u32, flags: 1, offset: 0, size: size as u64 };
        own(libc::ioctl(device.as_raw_fd(), UDMABUF_CREATE, &raw const create))
    }
}

#[test]
fn an_nv12_dma_buf_frame_draws_in_place() {
    let size = Size::new(64, 64);
    let VideoPixels::Nv12 { y, uv, color } = nv12_frame(size).pixels else { unreachable!("an NV12 frame") };
    // Both planes in one buffer, rows a stride apart as GPUs align them.
    let stride = 256;
    let chroma = stride * size.height as usize;
    let mut bytes = vec![0; chroma + stride * size.height.div_ceil(2) as usize];
    for (plane, start) in [(&y, 0), (&uv, chroma)] {
        for (row, data) in plane.data.chunks(plane.stride).enumerate() {
            bytes[start + row * stride..start + row * stride + data.len()].copy_from_slice(data);
        }
    }
    let Some(fd) = udmabuf(&bytes) else {
        eprintln!("skipped: no udmabuf");
        return;
    };
    let mut ran = false;
    for backend in [BackendType::Vulkan, BackendType::OpenGL] {
        let options = selected_backend()
            .filter(|&(selected, _)| selected == backend)
            .map_or_else(DeviceOptions::default, |(_, options)| options);
        let Some(device) = device_with(backend, options) else { continue };
        if !supports_dma_buf_import(&device) {
            eprintln!("skipped: {backend:?} device lacks DMA-BUF import support");
            continue;
        }
        ran = true;
        let planes = vec![
            DmaBufPlane { fd: fd.try_clone().unwrap(), offset: 0, stride: stride as u32 },
            DmaBufPlane { fd: fd.try_clone().unwrap(), offset: chroma as u32, stride: stride as u32 },
        ];
        let frame = GpuFrame::DmaBuf { fourcc: DRM_FORMAT_NV12, modifier: DRM_FORMAT_MOD_LINEAR, size, planes, color };
        let gpu = VideoFrame { size, pixels: VideoPixels::gpu(frame), time: None };
        let refused = Arc::new(AtomicBool::new(false));
        let players = Arc::new(DmaBufPlayers { frame: Mutex::new(Some(gpu)), refused: Arc::clone(&refused) });
        let map = video_map_on_device(players, device);
        let image = map.try_render().unwrap_or_else(|error| panic!("an NV12 dmabuf on {backend:?}: {error}"));
        assert!(!refused.load(Ordering::Acquire), "an NV12 dmabuf on {backend:?} was refused");
        assert_quarters(&image, &format!("an NV12 dmabuf on {backend:?}"));
    }
    if !ran {
        eprintln!("skipped: no dmabuf-capable backend selected");
    }
}
