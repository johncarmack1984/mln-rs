use mln_style::error::ErrorKind;
use mln_style::size::Size;

use super::unified::gpu_tests::portable_map as make_portable_map;
use super::unified::solid_background_style;
use crate::camera::LogicalExtent;
use crate::map::{Map, MapMode};
use crate::target::{
    ConsumerSync, DemandMode, DmaBufFormat, ExportKind, ExportKinds, ExportedRing, FrameDisposition, FrameTextureKind,
    GpuSync, MapTarget, SyncKind, SyncKinds,
};

fn portable_map(size: Size) -> Map {
    make_portable_map(MapMode::Continuous, size)
}

#[test]
fn non_ring_targets_reject_ring_operations() {
    let mut map = portable_map(Size::new(32, 32));
    assert!(map.ring_plan().is_none());
    assert_eq!(map.acquired_frames(), 0);
    assert_eq!(map.acquire_frame().unwrap_err().kind(), ErrorKind::InvalidState);
    assert_eq!(map.release_target().unwrap_err().kind(), ErrorKind::InvalidState);
    assert_eq!(
        map.restore_exported(LogicalExtent::new(Size::new(32, 32), 1.0)).unwrap_err().kind(),
        ErrorKind::InvalidState
    );

    map.set_target(MapTarget::Offscreen { size: Size::new(32, 32), device: None }).expect("attach offscreen");
    assert!(map.ring_plan().is_none());
    assert_eq!(map.acquire_frame().unwrap_err().kind(), ErrorKind::Unsupported);
    assert_eq!(map.release_target().unwrap_err().kind(), ErrorKind::Unsupported);
    assert_eq!(
        map.restore_exported(LogicalExtent::new(Size::new(32, 32), 1.0)).unwrap_err().kind(),
        ErrorKind::Unsupported
    );
}

#[test]
fn exported_ring_renders_resizes_with_held_frames_and_restores() {
    let ring = ExportedRing {
        depth: 2,
        kinds: ExportKinds::of(&ExportKind::BY_PREFERENCE),
        dma_buf_formats: vec![DmaBufFormat {
            fourcc: mln_gfx::export::DRM_FORMAT_ABGR8888,
            modifier: mln_gfx::export::DRM_FORMAT_MOD_LINEAR,
        }],
        android_hardware_buffer_usage: 0,
        keep_depth: false,
    };
    let mut map = portable_map(Size::new(32, 32));
    let target =
        MapTarget::Exported { size: Size::new(32, 32), ring, device: None, producer_sync_kinds: SyncKinds::NONE };
    if let Err(error) = map.set_target(target) {
        if error.kind() == ErrorKind::Unsupported {
            return;
        }
        panic!("attach exported ring: {error:?}");
    }

    let plan = map.ring_plan().expect("exported ring plan");
    assert_eq!(plan.depth, 2);
    assert!(plan.export_kind.is_some());
    assert!(plan.consumer.contains(SyncKind::CpuComplete));
    assert!(map.acquire_frame().expect("empty acquire").is_none());

    map.set_style_json(solid_background_style("#ff0000")).expect("load style");
    let rendered = map.render(DemandMode::IfChanged).expect("render frame 1");
    assert_eq!(rendered.disposition, FrameDisposition::Rendered);
    let held = map.acquire_frame().expect("acquire 1").expect("frame 1");
    assert_eq!(held.slot(), 0);
    assert_eq!(map.acquired_frames(), 1);
    assert_eq!(held.result().frame_generation, rendered.frame_generation);
    let tex = held.texture().expect("exported texture");
    assert_eq!(tex.size, mln_gfx::Size::new(32, 32));
    assert!(matches!(tex.kind, FrameTextureKind::Exported(_)));

    // Resizing with a fractional f64 scale preserves f64 precision in the extent and physical allocation.
    map.resize(LogicalExtent::new(Size::new(65, 36), 1.3)).expect("resize exported ring");
    let extent = map.snapshot().view.extent;
    assert_eq!(extent.scale_factor, 1.3);
    let expected_physical = extent.physical_size().expect("reported physical size");
    assert_eq!(expected_physical, Size::new(85, 47));
    assert_eq!(map.acquired_frames(), 1);

    let resized = map.render(DemandMode::IfChanged).expect("render resized");
    assert_eq!(resized.disposition, FrameDisposition::Rendered);
    let next = map.acquire_frame().expect("acquire resized").expect("resized frame");
    assert_eq!(next.slot(), 1);
    assert_eq!(
        next.texture().expect("resized texture").size,
        mln_gfx::Size::new(expected_physical.width, expected_physical.height)
    );
    assert_eq!(map.acquired_frames(), 2);

    // All slots held -> render returns TargetNotReady.
    let full = map.render(DemandMode::Force).expect("render full");
    assert_eq!(full.disposition, FrameDisposition::TargetNotReady);

    // Discarding the retired slot 0 does NOT quarantine slot 0's new-size image.
    map.discard_frame(held).expect("discard retired frame");
    assert_eq!(map.acquired_frames(), 1);

    let reused = map.render(DemandMode::Force).expect("render into slot 0");
    assert_eq!(reused.disposition, FrameDisposition::Rendered);
    let reused_frame = map.acquire_frame().expect("acquire reused").expect("reused frame");
    assert_eq!(reused_frame.slot(), 0);
    assert_eq!(
        reused_frame.texture().expect("reused texture").size,
        mln_gfx::Size::new(expected_physical.width, expected_physical.height)
    );

    // Releasing target while frames are held fails with InvalidState.
    assert_eq!(map.release_target().unwrap_err().kind(), ErrorKind::InvalidState);

    map.release_frame(next, ConsumerSync::of(GpuSync::of(SyncKind::CpuComplete))).expect("release slot 1");
    map.release_frame(reused_frame, ConsumerSync::of(GpuSync::of(SyncKind::CpuComplete))).expect("release slot 0");
    assert_eq!(map.acquired_frames(), 0);

    // Release exported images -> render returns TargetNotReady; restore_exported resumes rendering.
    assert!(map.release_target().expect("release exported target").is_none());
    assert_eq!(map.render(DemandMode::Force).expect("render released").disposition, FrameDisposition::TargetNotReady);

    map.restore_exported(LogicalExtent::new(Size::new(65, 24), 1.3)).expect("restore exported");
    let restored_extent = map.snapshot().view.extent;
    assert_eq!(restored_extent.scale_factor, 1.3);
    let restored_expected = restored_extent.physical_size().expect("restored physical size");
    assert_eq!(restored_expected, Size::new(85, 31));
    let restored = map.render(DemandMode::IfChanged).expect("render restored");
    assert_eq!(restored.disposition, FrameDisposition::Rendered);
    let frame = map.acquire_frame().expect("acquire restored").expect("restored frame");
    assert_eq!(
        frame.texture().expect("restored texture").size,
        mln_gfx::Size::new(restored_expected.width, restored_expected.height)
    );
    map.release_frame(frame, ConsumerSync::of(GpuSync::of(SyncKind::CpuComplete))).expect("release restored");
}

#[cfg(feature = "webgpu")]
mod webgpu_rings {
    use super::*;
    use crate::target::{BackendType, BorrowedRing, Device, DeviceOptions};

    fn webgpu_device() -> Option<Device> {
        match Device::with_backend(BackendType::WebGPU, DeviceOptions::default()) {
            Ok(device) => Some(device),
            Err(error) if error.kind() == ErrorKind::Unsupported => None,
            Err(error) => panic!("webgpu device: {error:?}"),
        }
    }

    fn make_textures(device: &Device, size: Size, count: usize) -> Vec<wgpu::Texture> {
        let Device::WebGpu(webgpu) = device else { unreachable!() };
        (0..count)
            .map(|_| {
                webgpu.device().create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d { width: size.width, height: size.height, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    texture_binding_view_dimension: None,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                })
            })
            .collect()
    }

    fn borrowed_ring(textures: &[wgpu::Texture], size: Size) -> BorrowedRing {
        BorrowedRing::webgpu(mln_wgpu::BorrowedTextures {
            textures: textures.to_vec(),
            size: mln_gfx::Size::new(size.width, size.height),
            depth_textures: Vec::new(),
        })
    }

    fn read_center_pixel(device: &Device, texture: &wgpu::Texture) -> [u8; 4] {
        let Device::WebGpu(webgpu) = device else { unreachable!() };
        let wgpu_device = webgpu.device();
        let queue = webgpu.queue();
        let width = texture.width();
        let height = texture.height();
        let bytes_per_row =
            (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(bytes_per_row * height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        let submission = queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = wgpu_device.poll(wgpu::PollType::Wait { submission_index: submission, timeout: None });
        rx.recv().expect("map recv").expect("map ok");
        let data = slice.get_mapped_range().expect("mapped range");
        let x = width / 2;
        let y = height / 2;
        let offset = (y * bytes_per_row + x * 4) as usize;
        [data[offset], data[offset + 1], data[offset + 2], data[offset + 3]]
    }

    #[test]
    fn borrowed_webgpu_ring_renders_acquires_replaces_and_quarantines() {
        let Some(device) = webgpu_device() else { return };
        let size = Size::new(32, 32);
        let textures = make_textures(&device, size, 3);

        let mut map = portable_map(size);
        map.set_target(MapTarget::Borrowed {
            size,
            ring: borrowed_ring(&textures, size),
            device: device.clone(),
            producer_sync_kinds: SyncKinds::of(&[SyncKind::QueueOrder]),
        })
        .expect("attach borrowed webgpu ring");

        let plan = map.ring_plan().expect("borrowed ring plan");
        assert_eq!(plan.depth, 3);
        assert_eq!(plan.producer, SyncKind::QueueOrder);
        assert!(plan.consumer.contains(SyncKind::QueueOrder));
        assert!(plan.consumer.contains(SyncKind::CpuComplete));
        assert_eq!(plan.export_kind, None);

        // Borrowed rings cannot use Map::resize directly.
        assert_eq!(map.resize(LogicalExtent::new(Size::new(64, 64), 1.0)).unwrap_err().kind(), ErrorKind::Unsupported);

        // Render red into slot 0, sample on the shared wgpu queue without read_pixels().
        map.set_style_json(solid_background_style("#ff0000")).expect("load red");
        let r1 = map.render(DemandMode::IfChanged).expect("render red");
        assert_eq!(r1.disposition, FrameDisposition::Rendered);
        assert_eq!(map.read_pixels().unwrap_err().kind(), ErrorKind::Unsupported);

        let f1 = map.acquire_frame().expect("acquire 1").expect("frame 1");
        assert_eq!(f1.slot(), 0);
        assert_eq!(f1.producer_sync(), GpuSync::of(SyncKind::QueueOrder));
        assert!(f1.accepts(SyncKind::QueueOrder));
        assert_eq!(f1.texture().expect("webgpu texture").kind, FrameTextureKind::WebGpu);
        assert_eq!(read_center_pixel(&device, &textures[f1.slot()]), [255, 0, 0, 255]);
        map.release_frame(f1, ConsumerSync::of(GpuSync::of(SyncKind::QueueOrder))).expect("release f1");
        assert_eq!(map.acquired_frames(), 0);

        // Multiple unacquired renders -> acquire_frame returns the newest and drops older ones.
        map.set_style_layer_property("bg", "background-color", r##""#00ff00""##).expect("set green");
        assert_eq!(map.render(DemandMode::IfChanged).expect("render green").disposition, FrameDisposition::Rendered);
        map.set_style_layer_property("bg", "background-color", r##""#0000ff""##).expect("set blue");
        let blue_res = map.render(DemandMode::IfChanged).expect("render blue");
        assert_eq!(blue_res.disposition, FrameDisposition::Rendered);

        let newest = map.acquire_frame().expect("acquire newest").expect("newest frame");
        assert_eq!(newest.result().frame_generation, blue_res.frame_generation);
        assert_eq!(read_center_pixel(&device, &textures[newest.slot()]), [0, 0, 255, 255]);
        assert!(map.acquire_frame().expect("no second unacquired").is_none());

        // Acquire the remaining 2 slots so all 3 are held -> render returns TargetNotReady.
        assert_eq!(map.render(DemandMode::Force).expect("render 2nd").disposition, FrameDisposition::Rendered);
        let held2 = map.acquire_frame().expect("acquire 2nd").expect("2nd");
        assert_eq!(map.render(DemandMode::Force).expect("render 3rd").disposition, FrameDisposition::Rendered);
        let held3 = map.acquire_frame().expect("acquire 3rd").expect("3rd");
        assert_eq!(map.acquired_frames(), 3);
        assert_eq!(map.render(DemandMode::Force).expect("render full").disposition, FrameDisposition::TargetNotReady);

        // set_ring and release_target fail while frames are acquired.
        let new_size = Size::new(40, 24);
        let new_textures = make_textures(&device, Size::new(80, 48), 3);
        assert_eq!(
            map.set_ring(LogicalExtent::new(new_size, 2.0), borrowed_ring(&new_textures, Size::new(80, 48)))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidState
        );
        assert_eq!(map.release_target().unwrap_err().kind(), ErrorKind::InvalidState);

        // Unsupported consumer sync kind returns frame + consumer unconsumed without quarantining.
        let bad_sync =
            map.release_frame(held3, ConsumerSync::of(GpuSync::of(SyncKind::SyncFd))).expect_err("unsupported sync");
        assert_eq!(bad_sync.error.kind(), ErrorKind::Unsupported);
        assert!(bad_sync.consumer.is_some());
        let held3 = bad_sync.frame.expect("unconsumed frame returned");
        assert_eq!(map.acquired_frames(), 3);

        // Discard all 3 slots -> all 3 slots are quarantined.
        map.discard_frame(held3).expect("discard held3");
        map.discard_frame(newest).expect("discard newest");
        map.discard_frame(held2).expect("discard held2");
        assert_eq!(map.acquired_frames(), 0);
        assert_eq!(
            map.render(DemandMode::IfChanged).expect("all quarantined").disposition,
            FrameDisposition::TargetNotReady
        );

        // Replacing with the same textures at a different logical size runs set_ring and preserves quarantine.
        let _sync = map
            .set_ring(LogicalExtent::new(Size::new(24, 24), 1.0), borrowed_ring(&textures, size))
            .expect("replace keeping quarantined textures");
        assert_eq!(
            map.render(DemandMode::Force).expect("still quarantined").disposition,
            FrameDisposition::TargetNotReady
        );

        // Replacing with fresh textures clears quarantine and updates logical extent + scale factor.
        let sync = map
            .set_ring(LogicalExtent::new(new_size, 2.0), borrowed_ring(&new_textures, Size::new(80, 48)))
            .expect("set fresh ring");
        assert_eq!(sync.kind, SyncKind::QueueOrder);
        assert_eq!(map.scale_factor(), 2.0);
        assert_eq!(map.snapshot().view.extent.size, new_size);

        let rendered_new = map.render(DemandMode::IfChanged).expect("render new ring");
        assert_eq!(rendered_new.disposition, FrameDisposition::Rendered);
        let frame_new = map.acquire_frame().expect("acquire new").expect("new frame");
        assert_eq!(frame_new.texture().expect("new texture").size, mln_gfx::Size::new(80, 48));
        assert_eq!(read_center_pixel(&device, &new_textures[frame_new.slot()]), [0, 0, 255, 255]);

        // Passing a frame to the wrong map returns the frame (and consumer sync) intact so the owning map can free it.
        let mut other_map = portable_map(size);
        let other_textures = make_textures(&device, size, 1);
        other_map
            .set_target(MapTarget::Borrowed {
                size,
                ring: borrowed_ring(&other_textures, size),
                device: device.clone(),
                producer_sync_kinds: SyncKinds::of(&[SyncKind::QueueOrder]),
            })
            .expect("attach other");
        let wrong_release = other_map
            .release_frame(frame_new, ConsumerSync::of(GpuSync::of(SyncKind::QueueOrder)))
            .expect_err("wrong map release");
        assert_eq!(wrong_release.error.kind(), ErrorKind::InvalidState);
        let wrong_discard = other_map
            .discard_frame(wrong_release.frame.expect("returned from wrong release"))
            .expect_err("wrong map discard");
        assert_eq!(wrong_discard.error.kind(), ErrorKind::InvalidState);
        map.release_frame(wrong_discard.frame, wrong_release.consumer.expect("returned consumer"))
            .expect("release on owning map");
        assert_eq!(map.acquired_frames(), 0);

        map.clear_target();
        assert!(!map.has_target());
        assert!(map.ring_plan().is_none());

        // Release target + set_ring flow on other_map keeps renderer alive and clears quarantine.
        other_map.set_style_json(solid_background_style("#ff00ff")).expect("load magenta");
        assert_eq!(
            other_map.render(DemandMode::IfChanged).expect("render other").disposition,
            FrameDisposition::Rendered
        );
        let other_frame = other_map.acquire_frame().expect("acquire other").expect("other frame");
        other_map.discard_frame(other_frame).expect("discard other");
        assert_eq!(
            other_map.render(DemandMode::Force).expect("other quarantined").disposition,
            FrameDisposition::TargetNotReady
        );
        let release_sync = other_map.release_target().expect("release other target").expect("borrowed sync");
        assert_eq!(release_sync.kind, SyncKind::QueueOrder);
        assert_eq!(
            other_map.render(DemandMode::Force).expect("other released").disposition,
            FrameDisposition::TargetNotReady
        );
        let restored_sync = other_map
            .set_ring(LogicalExtent::new(size, 1.0), borrowed_ring(&other_textures, size))
            .expect("restore other ring");
        assert_eq!(restored_sync.kind, SyncKind::CpuComplete);
        assert_eq!(
            other_map.render(DemandMode::IfChanged).expect("render restored").disposition,
            FrameDisposition::Rendered
        );
        let restored_frame = other_map.acquire_frame().expect("acquire restored").expect("restored frame");
        assert_eq!(read_center_pixel(&device, &other_textures[restored_frame.slot()]), [255, 0, 255, 255]);
        other_map
            .release_frame(restored_frame, ConsumerSync::of(GpuSync::of(SyncKind::QueueOrder)))
            .expect("release restored");
    }
}
