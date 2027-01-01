//! Video frames in GPU memory, imported through their DXGI shared handles.

use std::os::windows::io::AsRawHandle as _;

use mln_gfx::Size;
use mln_gfx::gpu::validation::TextureInfo;
use mln_gfx::gpu::{GpuError, GpuImage, TextureFormat, TextureId, TextureUsage};
use mln_gfx::video::{GpuFrame, ImportedPlanes, PlaneLayout};
use windows::Win32::Foundation::{E_OUTOFMEMORY, HANDLE};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON, D3D12_SHADER_RESOURCE_VIEW_DESC,
    D3D12_SHADER_RESOURCE_VIEW_DESC_0, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEX2D_SRV, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_NV12, DXGI_FORMAT_R8G8B8A8_UNORM,
};

use super::{D3d12Gpu, Garbage, Texture};
use crate::conv;
use crate::memory::TextureMemory;

/// One plane of a frame's resource: the format its view reads, its slice of
/// the resource and its size.
struct Plane {
    format: TextureFormat,
    slice: u32,
    size: Size,
}

/// The planes of a frame of `layout` in a shared resource,
/// `None` for a pair the backend doesn't import.
fn planes(layout: PlaneLayout, desc: &D3D12_RESOURCE_DESC, size: Size) -> Option<Vec<Plane>> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || desc.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
    {
        return None;
    }
    match (layout, desc.Format) {
        (PlaneLayout::Rgba, DXGI_FORMAT_B8G8R8A8_UNORM) => {
            Some(vec![Plane { format: TextureFormat::Bgra8Unorm, slice: 0, size }])
        }
        (PlaneLayout::Rgba, DXGI_FORMAT_R8G8B8A8_UNORM) => {
            Some(vec![Plane { format: TextureFormat::Rgba8Unorm, slice: 0, size }])
        }
        (PlaneLayout::Nv12, DXGI_FORMAT_NV12) => {
            let chroma = Size::new(size.width.div_ceil(2), size.height.div_ceil(2));
            Some(vec![
                Plane { format: TextureFormat::R8Unorm, slice: 0, size },
                Plane { format: TextureFormat::Rg8Unorm, slice: 1, size: chroma },
            ])
        }
        _ => None,
    }
}

impl D3d12Gpu {
    /// Opens `frame`'s shared texture and makes a texture of each of its
    /// planes, which hold the resource and `keep_alive` until they are
    /// freed, once the work that reads them has finished.
    ///
    /// The planes rest in the common state, as a texture that another device
    /// shares must between uses: draws that sample them promote them to a
    /// shader resource implicitly, and they decay back once the work ends.
    /// The frame's producer finished writing it before handing it over
    /// ([`GpuFrame::DxgiSharedHandle`]), so the queue waits for nothing.
    pub(super) fn import_frame(&mut self, frame: &GpuFrame, keep_alive: &GpuImage) -> Result<ImportedPlanes, GpuError> {
        let GpuFrame::DxgiSharedHandle { handle, layout, color } = frame else {
            return Err(GpuError::unsupported(format!("importing {} video frames", frame.kind())));
        };
        let mut resource: Option<ID3D12Resource> = None;
        // SAFETY: the frame owns the handle while the call reads it; the
        // resource the call opens holds its own reference.
        unsafe { self.device.device().OpenSharedHandle(HANDLE(handle.as_raw_handle()), &raw mut resource) }
            // A texture of another adapter, or one D3D12 can't open: the
            // player sends frames in memory instead.
            .map_err(|error| {
                let message = format!("opening the video frame's shared texture: {error}");
                if error.code() == E_OUTOFMEMORY {
                    GpuError::out_of_memory(message)
                } else {
                    GpuError::unsupported(message)
                }
            })?;
        let resource = resource.ok_or_else(|| GpuError::invalid("the video frame's handle names no resource"))?;
        // SAFETY: a plain query.
        let desc = unsafe { resource.GetDesc() };
        let Ok(width) = u32::try_from(desc.Width) else {
            return Err(GpuError::invalid("the video frame's texture is too wide"));
        };
        let size = Size::new(width, desc.Height);
        if size.is_empty() {
            return Err(GpuError::invalid("the video frame's texture is empty"));
        }
        let planes = planes(*layout, &desc, size)
            .ok_or_else(|| GpuError::unsupported(format!("cannot sample a {layout:?} video frame from {desc:?}")))?;
        let mut ids: Vec<TextureId> = Vec::with_capacity(planes.len());
        for plane in planes {
            let memory = TextureMemory::of_frame(resource.clone(), keep_alive.clone());
            match self.insert_plane(memory, &plane) {
                Ok(id) => ids.push(id),
                Err(error) => {
                    for id in ids {
                        if let Some(texture) = self.textures.remove(id) {
                            self.free(Garbage::Texture(texture));
                        }
                    }
                    return Err(error);
                }
            }
        }
        Ok(ImportedPlanes { layout: *layout, planes: ids, color: *color, external: false })
    }

    /// A sampled texture of `plane` of `memory`'s resource.
    fn insert_plane(&mut self, memory: TextureMemory, plane: &Plane) -> Result<TextureId, GpuError> {
        let device = self.device.device();
        let format = conv::texture_format(plane.format);
        let slot = self.srv_heap.allocate(device)?;
        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    PlaneSlice: plane.slice,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        // SAFETY: the view is of the resource, into a descriptor no work
        // reads.
        unsafe { device.CreateShaderResourceView(&memory.resource, Some(&raw const view), slot.handle) };
        let usage = TextureUsage { sampled: true, render_target: false, copy_src: false, transient: false };
        Ok(self.textures.insert(Texture {
            memory,
            info: TextureInfo { format: Some(plane.format), size: plane.size, usage, sample_count: 1 },
            format,
            rest: D3D12_RESOURCE_STATE_COMMON,
            srv: Some(slot),
            rtv: None,
            dsv: None,
            mipmapped: false,
            mips: Vec::new(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::os::windows::io::{FromRawHandle as _, OwnedHandle};
    use std::sync::Arc;

    use mln_gfx::gpu::{Gpu as _, ResourceId, TextureRegion, Wait};
    use mln_gfx::video::YuvColor;
    use windows::Win32::Foundation::GENERIC_ALL;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_HEAP_FLAG_SHARED, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, ID3D12DeviceChild,
    };
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC};
    use windows::core::{Interface as _, PCWSTR};

    use super::*;
    use crate::Device;

    fn shared_frame(
        device: &Device,
        format: DXGI_FORMAT,
        layout: PlaneLayout,
        size: Size,
        array_size: u16,
    ) -> GpuFrame {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size.width),
            Height: size.height,
            DepthOrArraySize: array_size,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut resource: Option<ID3D12Resource> = None;
        // SAFETY: plain D3D12 resource and NT shared handle creation for tests.
        let handle = unsafe {
            device
                .device()
                .CreateCommittedResource(
                    &raw const heap,
                    D3D12_HEAP_FLAG_SHARED,
                    &raw const desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &raw mut resource,
                )
                .expect("shared texture");
            let child: ID3D12DeviceChild = resource.expect("resource").cast().expect("device child");
            let handle =
                device.device().CreateSharedHandle(&child, None, GENERIC_ALL.0, PCWSTR::null()).expect("shared handle");
            OwnedHandle::from_raw_handle(handle.0)
        };
        GpuFrame::DxgiSharedHandle { handle, layout, color: YuvColor::default() }
    }

    #[test]
    fn a_frame_must_allow_shader_reads() {
        let mut desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            DepthOrArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let size = Size::new(8, 8);
        assert!(planes(PlaneLayout::Rgba, &desc, size).is_some());
        desc.Flags = D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
        assert!(planes(PlaneLayout::Rgba, &desc, size).is_none());
    }

    #[test]
    fn rejects_writes_to_imported_video_planes() {
        let device = Device::new(None).expect("a D3D12 device");
        let mut gpu = D3d12Gpu::new(&device).expect("D3d12Gpu");
        let frame = shared_frame(&device, DXGI_FORMAT_R8G8B8A8_UNORM, PlaneLayout::Rgba, Size::new(8, 8), 1);
        let imported = gpu.import_sampled_planes(&GpuImage::new(frame)).expect("imported planes");
        let region = TextureRegion { x: 0, y: 0, size: Size::new(1, 1) };
        let write = gpu.write_texture(imported.planes[0], region, &[0, 0, 0, 255]);
        assert!(
            matches!(write, Err(ref e) if matches!(e.kind(), mln_gfx::gpu::GpuErrorKind::Invalid(_))),
            "expected Invalid on write_texture, got {write:?}"
        );
        for plane in imported.planes {
            gpu.destroy(ResourceId::Texture(plane)).expect("destroy plane");
        }
        gpu.flush(Wait::UntilDone).expect("flush");
    }

    #[test]
    fn imported_planes_hold_owner_until_gpu_finishes() {
        let device = Device::new(None).expect("a D3D12 device");
        let mut gpu = D3d12Gpu::new(&device).expect("D3d12Gpu");
        let lease = Arc::new(());
        let held = Arc::downgrade(&lease);
        let frame = shared_frame(&device, DXGI_FORMAT_B8G8R8A8_UNORM, PlaneLayout::Rgba, Size::new(4, 4), 1);
        let image = GpuImage::new(frame).with_owner(lease);
        let imported = gpu.import_sampled_planes(&image).expect("imported");
        drop(image);
        assert!(held.upgrade().is_some(), "plane holds the lease");

        for plane in imported.planes {
            gpu.destroy(ResourceId::Texture(plane)).expect("destroy plane");
        }
        assert!(held.upgrade().is_some(), "garbage waits for flush");
        gpu.flush(Wait::UntilDone).expect("flush");
        assert!(held.upgrade().is_none(), "GPU finished and released lease");
    }

    #[test]
    fn unsupported_formats_mismatched_layouts_and_texture_arrays_fail() {
        let device = Device::new(None).expect("a D3D12 device");
        let mut gpu = D3d12Gpu::new(&device).expect("D3d12Gpu");
        let cases = [
            (DXGI_FORMAT_R16G16B16A16_FLOAT, PlaneLayout::Rgba, 1),
            (DXGI_FORMAT_B8G8R8A8_UNORM, PlaneLayout::Nv12, 1),
            (DXGI_FORMAT_B8G8R8A8_UNORM, PlaneLayout::Rgba, 2),
        ];
        for (format, layout, array_size) in cases {
            let frame = shared_frame(&device, format, layout, Size::new(4, 4), array_size);
            assert!(
                matches!(gpu.import_sampled_planes(&GpuImage::new(frame)), Err(ref e) if matches!(e.kind(), mln_gfx::gpu::GpuErrorKind::Unsupported(_)))
            );
        }
    }
}
