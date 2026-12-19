use std::cell::Cell;
use std::rc::Rc;

use ash::vk;
use mln_builtins::conformance::{assert_checks_pass, custom_layers, foreign_ids, imported_textures, wall_quads};
use mln_builtins::shaders::{every_program, projection_variants};
use mln_gfx::gpu::{
    ColorAttachment, Gpu as _, GpuError, LoadOp, PassDesc, TextureDesc, TextureFormat, TextureRegion, TextureUsage,
    Wait, read_texels,
};
use mln_gfx::{Rgba, Size};

use crate::{ImportedImage, VulkanGpu};

/// Each check passes on a backend of its own.
#[test]
fn the_backend_passes_the_conformance_checks() {
    let Some(device) = super::device() else {
        return;
    };
    assert_checks_pass(&[("wall_quads", wall_quads)], || Some(VulkanGpu::new(&device).expect("VulkanGpu")));
}

// The pipelines that a device's backends made are in the disk cache once the
// device drops, for the next process on the GPU to start from, unless the
// driver keeps caches per device (MoltenVK).
#[test]
fn a_dropped_device_leaves_its_pipelines_in_the_disk_cache() {
    let Some(device) = super::device() else {
        return;
    };
    let dir = tempfile::tempdir().expect("a temporary directory");
    mln_gfx::disk_cache::set_directory(Some(dir.path().to_owned()));
    assert_checks_pass(&[("wall_quads", wall_quads)], || Some(VulkanGpu::new(&device).expect("VulkanGpu")));
    let properties = *device.shared.properties();
    let driver = crate::device::driver_id(device.shared.instance(), device.shared.physical_device(), &properties, None);
    drop(device);
    if driver == Some(vk::DriverId::MOLTENVK) {
        assert!(crate::pipeline_cache::stored(&properties).is_none());
        return;
    }
    let data = crate::pipeline_cache::stored(&properties).expect("the pipeline cache's entry");
    // VkPipelineCacheHeaderVersionOne: its length, its version, the vendor
    // ID and the device ID.
    let word = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().expect("four bytes"));
    assert_eq!(word(4), vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32);
    assert_eq!((word(8), word(12)), (properties.vendor_id, properties.device_id));
}

#[test]
fn backends_on_one_device_share_their_pipeline_cache() {
    let Some(device) = super::device() else {
        return;
    };
    let first = VulkanGpu::new(&device).expect("VulkanGpu");
    let second = VulkanGpu::new(&device).expect("VulkanGpu");
    assert_ne!(first.pipeline_cache_handle(), vk::PipelineCache::null());
    assert_eq!(first.pipeline_cache_handle(), second.pipeline_cache_handle());
}

#[test]
fn a_backend_rejects_another_backends_ids() {
    let Some(device) = super::device() else {
        return;
    };
    let mut first = VulkanGpu::new(&device).expect("VulkanGpu");
    let mut second = VulkanGpu::new(&device).expect("VulkanGpu");
    foreign_ids(&mut first, &mut second).expect("the valid calls");
}

// What `destroy_later` destroys waits for the next flush, or goes with the
// `Gpu`.
#[test]
fn destroy_later_waits_for_the_next_submit() {
    let Some(device) = super::device() else {
        return;
    };
    let mut gpu = VulkanGpu::new(&device).expect("VulkanGpu");
    let destroyed = Rc::new(Cell::new(0));
    let count = |destroyed: &Rc<Cell<u32>>| {
        let destroyed = Rc::clone(destroyed);
        move |_: &ash::Device| destroyed.set(destroyed.get() + 1)
    };
    gpu.destroy_later(count(&destroyed));
    assert_eq!(destroyed.get(), 0, "before the flush");
    gpu.flush(Wait::UntilDone).expect("the flush");
    assert_eq!(destroyed.get(), 1, "after the flush");
    gpu.destroy_later(count(&destroyed));
    drop(gpu);
    assert_eq!(destroyed.get(), 2, "with the Gpu");
}

// Every program compiles for `Gpu`, which maps each binding to an id, with
// every property per vertex and every property as a uniform, in both
// projections.
#[test]
fn every_program_compiles_for_gpu() {
    let Some(device) = super::device() else {
        return;
    };
    let mut gpu = VulkanGpu::new(&device).expect("VulkanGpu");
    for program in every_program().filter(|program| program.sources.spirv.is_some()) {
        for &variant in projection_variants(program) {
            for uniforms in [&[][..], program.properties] {
                let key = program.variant_key(uniforms, variant);
                if let Err(error) = gpu.create_shader(&key) {
                    panic!("{key:?}: {error}");
                }
            }
        }
    }
}

#[test]
fn custom_layers_get_the_backends_encoder_and_pass() {
    let Some(device) = super::device() else {
        return;
    };
    custom_layers(
        &mut VulkanGpu::new(&device).expect("VulkanGpu"),
        |lent| assert!(lent.is::<crate::CustomLayerEncoder>()),
        |lent| {
            let lent = lent.downcast_mut::<crate::CustomLayerPass>().expect("a Vulkan pass");
            assert_eq!(lent.color_format, vk::Format::R8G8B8A8_UNORM);
            assert_eq!(lent.depth_stencil_format, vk::Format::UNDEFINED);
        },
    )
    .expect("the frames");
}

#[test]
fn imported_textures_draw_like_the_backends_own() {
    let Some(device) = super::device() else {
        return;
    };
    imported_textures(&mut VulkanGpu::new(&device).expect("VulkanGpu"), |gpu, texture| {
        let imported = gpu.as_imported(texture).expect("a texture of the backend's");
        gpu.import_image(&imported)
    })
    .expect("the frames");
}

// An image of another queue family is acquired by a pass that loads it, and
// by a readback, and released after each flush that draws into it; a
// semaphore that a flush signals reaches its value once the flush is done.
#[test]
fn imported_images_go_to_their_queue_family_and_signal() {
    let Some(device) = super::device() else {
        return;
    };
    let mut gpu = VulkanGpu::new(&device).expect("VulkanGpu");
    let size = Size { width: 4, height: 4 };
    let owned = gpu
        .create_texture(&TextureDesc {
            label: "native",
            size,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage { render_target: true, copy_src: true, ..TextureUsage::default() },
            mipmapped: false,
        })
        .unwrap();
    let imported = gpu.as_imported(owned).unwrap();
    let external = ImportedImage { release_to: Some(vk::QUEUE_FAMILY_EXTERNAL), ..imported };
    let sampled = ImportedImage { usage: TextureUsage { sampled: true, ..imported.usage }, ..external };
    assert!(matches!(gpu.import_image(&sampled), Err(GpuError::Invalid(_))), "no draw acquires it");
    let external = gpu.import_image(&external).unwrap();
    let passes = |gpu: &mut VulkanGpu, loads: &[LoadOp<Rgba>]| {
        for &load in loads {
            let color = Some(ColorAttachment { texture: external, load });
            gpu.begin_pass(&PassDesc { label: "external", color, depth_stencil: None })?;
            gpu.end_pass()?;
        }
        gpu.flush(Wait::No)
    };
    let red = Rgba::new(1.0, 0.0, 0.0, 1.0);
    passes(&mut gpu, &[LoadOp::Clear(red)]).unwrap();
    passes(&mut gpu, &[LoadOp::Load, LoadOp::Load]).unwrap();
    assert_eq!(read_texels(&mut gpu, external, TextureRegion::whole(size)).unwrap()[..4], [255, 0, 0, 255]);

    let vk_device = device.ash_device();
    let mut type_info = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
    // SAFETY: the create info is valid for the device.
    let timeline =
        unsafe { vk_device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut type_info), None) }
            .expect("a timeline semaphore");
    gpu.signal_after_next_submit(timeline, Some(7));
    gpu.flush(Wait::No).expect("the flush");
    let (semaphores, values) = ([timeline], [7]);
    let wait = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
    // SAFETY: the semaphore is alive and a submit signals the value.
    unsafe { vk_device.wait_semaphores(&wait, u64::MAX) }.expect("the signal");
    gpu.wait_before_using(external, timeline, Some(7), vk::PipelineStageFlags::ALL_COMMANDS).unwrap();
    passes(&mut gpu, &[LoadOp::Load]).expect("a flush that waits for the signal");
    gpu.flush(Wait::UntilDone).expect("the flushes");
    // SAFETY: no submit uses the semaphore any more.
    unsafe { vk_device.destroy_semaphore(timeline, None) };
}

#[test]
fn dynamic_images_copy_the_producers_rows_in_order() {
    use std::sync::Arc;
    let Some(device) = super::device() else { return };
    let mut gpu = VulkanGpu::new(&device).unwrap();
    let size = Size::new(2, 2);
    let bytes = [1, 2, 3, 4, 11, 22, 33, 44, 55, 66, 77, 88, 91, 92, 93, 255];
    let desc = TextureDesc {
        label: "image",
        size,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage { sampled: true, copy_src: true, ..Default::default() },
        mipmapped: false,
    };
    let src = gpu.create_texture(&desc).unwrap();
    gpu.write_texture(src, TextureRegion::whole(size), &bytes).unwrap();
    gpu.flush(Wait::UntilDone).unwrap();
    let original = gpu.as_imported(src).unwrap();
    let cmd = gpu.begin_recording().unwrap();
    crate::allocation::transition_image(
        device.ash_device(),
        cmd,
        original.image,
        vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        },
        (original.layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
        (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ),
        (vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER),
    );
    gpu.submit_recording(cmd).unwrap();
    gpu.flush(Wait::UntilDone).unwrap();
    // SAFETY: the producer texture belongs to this GPU and stays in transfer
    // source layout until the test's synchronous readback finishes.
    let image = unsafe { crate::VulkanImage::new(&device, original.image, size, Arc::new(())) };
    let source = mln_gfx::gpu::GpuImage::new(image);
    let dest = gpu.create_texture(&desc).unwrap();
    let copy = mln_gfx::gpu::TextureCopy { source: TextureRegion::whole(size), x: 0, y: 0 };
    gpu.write_texture_from_gpu(dest, &source, &[copy]).unwrap();
    drop(source);
    assert_eq!(read_texels(&mut gpu, dest, TextureRegion::whole(size)).unwrap(), bytes);
}

#[test]
fn allocated_vulkan_image_with_layout_and_timeline_sync_copies_and_signals_release() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct ReleaseFlag(Arc<AtomicBool>);
    impl Drop for ReleaseFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let Some(device) = super::device() else { return };
    let mut gpu = VulkanGpu::new(&device).unwrap();
    let size = Size::new(2, 2);
    let bytes = [10u8, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 100, 110, 120, 255];

    let allocated = crate::AllocatedImage::allocate(&device, size, None).unwrap();
    assert_eq!(crate::AllocatedImage::INITIAL_LAYOUT, vk::ImageLayout::UNDEFINED);
    // Seed the allocated image via a transfer copy from a staging texture, leaving it in GENERAL layout.
    let desc = TextureDesc {
        label: "seed",
        size,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage { sampled: true, copy_src: true, ..Default::default() },
        mipmapped: false,
    };
    let seed = gpu.create_texture(&desc).unwrap();
    gpu.write_texture(seed, TextureRegion::whole(size), &bytes).unwrap();
    gpu.flush(Wait::UntilDone).unwrap();
    let seed_imported = gpu.as_imported(seed).unwrap();
    let cmd = gpu.begin_recording().unwrap();
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    crate::allocation::transition_image(
        device.ash_device(),
        cmd,
        seed_imported.image,
        range,
        (seed_imported.layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
        (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ),
        (vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER),
    );
    crate::allocation::transition_image(
        device.ash_device(),
        cmd,
        allocated.image(),
        range,
        (vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
        (vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE),
        (vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER),
    );
    let copy_region = vk::ImageCopy {
        src_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        src_offset: vk::Offset3D::default(),
        dst_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        dst_offset: vk::Offset3D::default(),
        extent: vk::Extent3D { width: size.width, height: size.height, depth: 1 },
    };
    // SAFETY: both images are live and in TRANSFER_SRC/DST_OPTIMAL.
    unsafe {
        device.ash_device().cmd_copy_image(
            cmd,
            seed_imported.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            allocated.image(),
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[copy_region],
        );
    }
    crate::allocation::transition_image(
        device.ash_device(),
        cmd,
        allocated.image(),
        range,
        (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL),
        (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::MEMORY_READ),
        (vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::ALL_COMMANDS),
    );
    gpu.submit_recording(cmd).unwrap();
    gpu.flush(Wait::UntilDone).unwrap();

    let timeline = if device.features().timeline_semaphores {
        let mut type_info =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(1);
        let create = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        // SAFETY: valid timeline semaphore create info.
        Some(unsafe { device.ash_device().create_semaphore(&create, None) }.unwrap())
    } else {
        None
    };

    let released = Arc::new(AtomicBool::new(false));
    let ready = timeline.map(|semaphore| crate::VulkanReady::TimelineSemaphore { semaphore, value: 1 });
    let source =
        allocated.as_frame(vk::ImageLayout::GENERAL, ready).with_owner(Arc::new(ReleaseFlag(Arc::clone(&released))));
    let dest = gpu.create_texture(&desc).unwrap();
    let copy = mln_gfx::gpu::TextureCopy { source: TextureRegion::whole(size), x: 0, y: 0 };
    gpu.write_texture_from_gpu(dest, &source, &[copy]).unwrap();
    drop(source);
    assert_eq!(read_texels(&mut gpu, dest, TextureRegion::whole(size)).unwrap(), bytes);
    gpu.flush(Wait::UntilDone).unwrap();
    assert!(released.load(Ordering::Acquire));
    if let Some(sem) = timeline {
        // SAFETY: no submit uses `sem` any more.
        unsafe { device.ash_device().destroy_semaphore(sem, None) };
    }
}
