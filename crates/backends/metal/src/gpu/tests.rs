use std::sync::Barrier;

use mln_builtins::conformance::{assert_checks_pass, custom_layers, foreign_ids, imported_textures};
use mln_builtins::layers::circle::programs::CIRCLE;
use mln_builtins::layers::fill_extrusion::programs::FILL_EXTRUSION_PULLED;
use mln_gfx::Rgba;
use mln_gfx::gpu::ColorAttachment;
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::bindings::GLOBAL_INDEX_ID;
use mln_gfx::shaders::program::BufferKind;
use objc2::runtime::NSObjectProtocol as _;
use objc2::{msg_send, sel};
use objc2_metal::MTLSharedEvent as _;

use super::*;
use crate::shaders::shader_source::first_vertex_buffer;

/// Each check passes on a backend of its own. Metal runs none of its own,
/// and not `wall_quads`: its devices never rasterize on the CPU
/// (`Caps::cpu_rasterizer`), so the program of wall quads has no MSL.
#[test]
fn the_backend_passes_the_conformance_checks() {
    let device = Device::new(None).expect("Metal device");
    assert_checks_pass(&[], || Some(MetalGpu::new(&device)));
}

#[test]
fn shader_tables_fit_before_vertex_buffers_for_every_program() {
    use mln_builtins::shaders::{every_program, projection_variants};

    for program in every_program().filter(|program| program.sources.msl.is_some()) {
        let first_vb = first_vertex_buffer(program);
        for &projection in projection_variants(program) {
            for uniforms in [&[][..], program.properties] {
                let key = program.variant_key(uniforms, projection);
                let table = shader_table(&key, true);
                let mut storage_vertex = false;
                let mut storage_fragment = false;
                for buffer in key.buffers() {
                    if matches!(buffer.kind, BufferKind::Storage { .. }) {
                        storage_vertex |= buffer.stages.vertex();
                        storage_fragment |= buffer.stages.fragment();
                    }
                    if buffer.stages.vertex()
                        && let Some(first) = first_vb
                    {
                        assert!(
                            buffer.id.index() < first,
                            "{}: buffer {} collides with first vertex buffer {first}",
                            program.name,
                            buffer.name
                        );
                    }
                }
                let global =
                    table.bindings.iter().find(|(res, _)| *res == Resource::GlobalIndex).map(|(_, slot)| *slot);
                let expected_global = (storage_vertex || storage_fragment).then_some(Slot {
                    index: GLOBAL_INDEX_ID.index(),
                    vertex: storage_vertex,
                    fragment: storage_fragment,
                });
                assert_eq!(global, expected_global, "{key:?}");
                for (slot, texture) in key.textures() {
                    let has_tex = table.bindings.iter().any(|(res, _)| *res == Resource::Texture(slot));
                    let has_sampler = table.bindings.iter().any(|(res, _)| *res == Resource::Sampler(slot));
                    assert!(has_tex, "{key:?} missing texture {slot}");
                    assert_eq!(has_sampler, texture.sampled(), "{key:?} sampler mismatch for {slot}");
                }
            }
        }
    }
}

#[test]
fn shader_table_respects_variants_and_texel_reads() {
    let mercator = shader_table(&CIRCLE.variant_key(&[], ProjectionVariant::Mercator), true);
    let ground_slot = CIRCLE.texture_slot("ground_depth");
    assert!(!mercator.bindings.iter().any(|(res, _)| *res == Resource::Texture(ground_slot)));
    assert!(
        mercator
            .bindings
            .contains(&(Resource::GlobalIndex, Slot { index: GLOBAL_INDEX_ID.index(), vertex: true, fragment: false }))
    );

    let terrain = shader_table(&CIRCLE.variant_key(&[], ProjectionVariant::Terrain), true);
    assert!(terrain.bindings.contains(&(
        Resource::Texture(ground_slot),
        Slot { index: ground_slot.index(), vertex: true, fragment: false }
    )));
    assert!(!terrain.bindings.iter().any(|(res, _)| *res == Resource::Sampler(ground_slot)));

    let paint_id = FILL_EXTRUSION_PULLED.buffer_id("featureRows");
    let per_vertex = shader_table(&FILL_EXTRUSION_PULLED.variant_key(&[], ProjectionVariant::Mercator), true);
    assert!(per_vertex.bindings.iter().any(|(res, _)| *res == Resource::Buffer(paint_id)));

    let all_uniform = shader_table(
        &FILL_EXTRUSION_PULLED.variant_key(FILL_EXTRUSION_PULLED.properties, ProjectionVariant::Mercator),
        true,
    );
    assert!(!all_uniform.bindings.iter().any(|(res, _)| *res == Resource::Buffer(paint_id)));
}

#[test]
fn a_backend_rejects_another_backends_ids() {
    let device = Device::new(None).expect("Metal device");
    foreign_ids(&mut MetalGpu::new(&device), &mut MetalGpu::new(&device)).expect("the valid calls");
}

// What a flush uses stays, though destroyed, until its command buffers
// finish.
#[test]
fn a_destroyed_buffer_stays_for_the_flushes_before() {
    let device = Device::new(None).expect("Metal device");
    let mut gpu = MetalGpu::new(&device);
    let buffer = gpu.create_buffer(&BufferDesc { label: "test", usage: BufferUsage::Vertex, size: 4 }).unwrap();
    gpu.write_buffer(buffer, 0, &[1, 2, 3, 4]).unwrap();
    let target = gpu
        .create_texture(&TextureDesc {
            label: "target",
            size: Size { width: 4, height: 4 },
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage { render_target: true, ..Default::default() },
            mipmapped: false,
            sample_count: 1,
        })
        .unwrap();
    let pass = PassDesc {
        label: "clear",
        color: Some(ColorAttachment::stored(target, LoadOp::Clear(Rgba::new(0.0, 0.0, 0.0, 1.0)))),
        depth_stencil: None,
    };
    let texel = TextureRegion { x: 0, y: 0, size: Size { width: 1, height: 1 } };
    assert!(
        matches!(gpu.write_texture(target, texel, &[0; 4]), Err(ref e) if matches!(e.kind(), mln_gfx::gpu::GpuErrorKind::Invalid(_))),
        "the target isn't sampled"
    );
    gpu.begin_pass(&pass).unwrap();
    gpu.end_pass().unwrap();
    gpu.flush(Wait::No).unwrap();
    gpu.destroy(ResourceId::Buffer(buffer)).unwrap();
    gpu.destroy(ResourceId::Texture(target)).unwrap();
    gpu.flush(Wait::UntilDone).unwrap();
    assert!(gpu.in_flight.is_empty());
}

// A command buffer finishes once its completed handlers run, not once its
// status says so: Metal reports it completed before running them, and its
// API validation counts its references to what it uses until then.
#[test]
fn a_flush_finishes_once_its_completed_handlers_run() {
    let device = Device::new(None).expect("Metal device");
    let mut gpu = MetalGpu::new(&device);
    // Holds up the completed handlers of the next flush's command buffer,
    // after it reports that it completed, with a handler of Metal's own
    // command buffer under API validation's wrappers, which runs before
    // theirs. The handler meets the test at `gate` as it starts, and waits
    // there again until the test has looked.
    let gate = Arc::new(Barrier::new(2));
    gpu.before_commit = Some(Box::new({
        let gate = Arc::clone(&gate);
        move |command_buffer| {
            let mut inner = command_buffer.retain();
            while inner.respondsToSelector(sel!(baseObject)) {
                // SAFETY: API validation's wrappers wrap a command buffer.
                inner = unsafe { msg_send![&*inner, baseObject] };
            }
            let gate = Arc::clone(&gate);
            let hold = RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                gate.wait();
                gate.wait();
            });
            // SAFETY: the block is valid, and Metal copies it.
            unsafe { inner.addCompletedHandler(RcBlock::as_ptr(&hold)) };
        }
    }));
    let buffer = gpu.create_buffer(&BufferDesc { label: "test", usage: BufferUsage::Vertex, size: 1008 }).unwrap();
    gpu.write_buffer(buffer, 0, &[1; 1008]).unwrap();
    gpu.flush(Wait::No).unwrap();
    gpu.before_commit = None;
    gate.wait();
    gpu.retire();
    assert!(!gpu.in_flight.is_empty(), "finished before the completed handlers");
    gate.wait();
    gpu.flush(Wait::UntilDone).unwrap();
    assert!(gpu.in_flight.is_empty());
}

#[test]
fn custom_layers_get_the_backends_encoder_and_pass() {
    let device = Device::new(None).expect("Metal device");
    custom_layers(
        &mut MetalGpu::new(&device),
        |lent| assert!(lent.is::<CustomLayerEncoder>()),
        |lent| {
            let lent = lent.downcast_mut::<CustomLayerPass>().expect("a Metal pass");
            assert_eq!(lent.formats.color, MTLPixelFormat::RGBA8Unorm);
            assert_eq!(lent.formats.depth, None);
        },
    )
    .expect("the frames");
}

#[test]
fn imported_textures_draw_like_the_backends_own() {
    let device = Device::new(None).expect("Metal device");
    imported_textures(&mut MetalGpu::new(&device), |gpu, texture| {
        let Texture { texture, format, .. } = gpu.texture(texture)?;
        let (texture, format) = (texture.clone(), *format);
        gpu.import_texture(&texture, format)
    })
    .expect("the frames");
}

// A flush signals an event once its commands are done, and a pass that
// draws into a texture waits for the event's value.
#[test]
fn flushes_wait_for_and_signal_events() {
    let device = Device::new(None).expect("Metal device");
    let mut gpu = MetalGpu::new(&device);
    let shared = device.device().newSharedEvent().expect("a shared event");
    let event = ProtocolObject::<dyn MTLEvent>::from_ref(&*shared);
    gpu.signal_after_next_submit(event, 1);
    gpu.flush(Wait::UntilDone).unwrap();
    assert_eq!(shared.signaledValue(), 1);
    let target = gpu
        .create_texture(&TextureDesc {
            label: "target",
            size: Size { width: 4, height: 4 },
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage { render_target: true, ..Default::default() },
            mipmapped: false,
            sample_count: 1,
        })
        .unwrap();
    let pass = PassDesc {
        label: "clear",
        color: Some(ColorAttachment::stored(target, LoadOp::Clear(Rgba::new(0.0, 0.0, 0.0, 1.0)))),
        depth_stencil: None,
    };
    gpu.wait_before_using(target, event, 1).unwrap();
    gpu.signal_after_next_submit(event, 2);
    gpu.begin_pass(&pass).unwrap();
    gpu.end_pass().unwrap();
    gpu.flush(Wait::UntilDone).unwrap();
    assert_eq!(shared.signaledValue(), 2);
}

#[test]
fn a_faulted_command_buffer_fails_flush_and_readback() {
    let device = Device::new(None).expect("Metal device");
    let mut gpu = MetalGpu::new(&device);
    let fault = Arc::new(Completion::default());
    fault.set(Some("GPU page fault".to_owned()));
    gpu.submitted += 1;
    gpu.in_flight.push_back((gpu.submitted, fault));
    let error = gpu.flush(Wait::No).expect_err("a faulted command buffer fails flush");
    assert!(error.to_string().contains("GPU page fault"), "{error}");
    gpu.flush(Wait::No).expect("drained after reporting once");

    let target = gpu
        .create_texture(&TextureDesc {
            label: "target",
            size: Size { width: 4, height: 4 },
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage { render_target: true, copy_src: true, ..Default::default() },
            mipmapped: false,
            sample_count: 1,
        })
        .unwrap();
    let fault = Arc::new(Completion::default());
    fault.set(Some("readback fault".to_owned()));
    gpu.submitted += 1;
    gpu.in_flight.push_back((gpu.submitted, fault));
    let readback = gpu.read_texture(target, TextureRegion::whole(Size { width: 4, height: 4 })).unwrap();
    let error = gpu.take_readback(readback, Wait::UntilDone).expect_err("a faulted command buffer fails readback");
    assert!(error.to_string().contains("readback fault"), "{error}");
    assert!(
        matches!(gpu.take_readback(readback, Wait::No), Err(ref e) if matches!(e.kind(), mln_gfx::gpu::GpuErrorKind::UnknownId("readback")))
    );
}

#[test]
fn small_buffers_share_pages_and_zero_reused_slots() {
    let device = Device::new(None).expect("Metal device");
    let mut gpu = MetalGpu::new(&device);

    let mut shared = Vec::new();
    for i in 0..64 {
        let usage = if i % 2 == 0 { BufferUsage::Uniform } else { BufferUsage::Storage };
        let id = gpu.create_buffer(&BufferDesc { label: "shared", usage, size: 64 }).unwrap();
        let entry = gpu.buffers.require(id).unwrap();
        assert_eq!(entry.offset % BUFFER_OFFSET_ALIGNMENT as usize, 0);
        shared.push(id);
    }
    assert_eq!(gpu.shared_pages.page_count(), 1);

    let mut private = Vec::new();
    for i in 0..64 {
        let usage = if i % 2 == 0 { BufferUsage::Vertex } else { BufferUsage::Index };
        let id = gpu.create_buffer(&BufferDesc { label: "private", usage, size: 64 }).unwrap();
        let entry = gpu.buffers.require(id).unwrap();
        if usage == BufferUsage::Vertex {
            assert_eq!(entry.offset % BUFFER_OFFSET_ALIGNMENT as usize, 0);
        } else {
            assert_eq!(entry.offset % 4, 0);
        }
        private.push(id);
    }
    assert_eq!(gpu.private_pages.page_count(), 1);

    // Keep the first shared slot alive so the page stays live; dirty and free
    // the last slot, flush, and verify its replacement reuses the exact same
    // backing buffer and offset with all windows zeroed.
    let last = shared.pop().unwrap();
    let (old_ptr, old_offset, window_bytes) = {
        let entry = gpu.buffers.require(last).unwrap();
        let stride = entry.windows.as_ref().unwrap().stride() as usize;
        let window_bytes = stride * WINDOWS;
        // SAFETY: shared buffer is idle and owns `[entry.offset..entry.offset + window_bytes]`.
        unsafe {
            std::ptr::write_bytes(entry.buffer.contents().as_ptr().cast::<u8>().add(entry.offset), 0xAB, window_bytes);
        }
        (Retained::as_ptr(&entry.buffer), entry.offset, window_bytes)
    };
    gpu.destroy(ResourceId::Buffer(last)).unwrap();
    gpu.flush(Wait::UntilDone).unwrap();
    let reused = gpu.create_buffer(&BufferDesc { label: "reused", usage: BufferUsage::Uniform, size: 64 }).unwrap();
    let entry = gpu.buffers.require(reused).unwrap();
    assert_eq!(Retained::as_ptr(&entry.buffer), old_ptr);
    assert_eq!(entry.offset, old_offset);
    // SAFETY: shared buffer is idle and owns `[old_offset..old_offset + window_bytes]`.
    let bytes = unsafe {
        std::slice::from_raw_parts(entry.buffer.contents().as_ptr().cast::<u8>().add(old_offset), window_bytes)
    };
    assert!(bytes.iter().all(|&b| b == 0), "reused shared page slot was not zeroed across all windows");

    for id in shared {
        gpu.destroy(ResourceId::Buffer(id)).unwrap();
    }
    for id in private {
        gpu.destroy(ResourceId::Buffer(id)).unwrap();
    }
    gpu.destroy(ResourceId::Buffer(reused)).unwrap();

    // Oversized buffers fail cleanly without wrapping or panicking.
    for usage in [BufferUsage::Uniform, BufferUsage::Storage, BufferUsage::Vertex, BufferUsage::Index] {
        assert!(matches!(
            gpu.create_buffer(&BufferDesc { label: "huge", usage, size: u64::MAX }),
            Err(ref e) if matches!(e.kind(), mln_gfx::gpu::GpuErrorKind::Invalid(_))
        ));
    }
}

#[test]
fn stage_bound_tracks_offset_only_and_global_index_transitions() {
    let device = Device::new(None).expect("Metal device");
    let buf_a =
        device.device().newBufferWithLength_options(512, MTLResourceOptions::StorageModeShared).expect("buffer A");
    let buf_b =
        device.device().newBufferWithLength_options(512, MTLResourceOptions::StorageModeShared).expect("buffer B");
    let mut table: [Option<BoundBuffer>; MAX_BUFFERS] = std::array::from_fn(|_| None);

    assert_eq!(record_buffer(&mut table, 2, &buf_a, 0), BufferBind::Changed);
    assert_eq!(record_buffer(&mut table, 2, &buf_a, 0), BufferBind::Same);
    assert_eq!(record_buffer(&mut table, 2, &buf_a, 256), BufferBind::OffsetOnly);
    assert_eq!(record_buffer(&mut table, 2, &buf_a, 256), BufferBind::Same);
    assert_eq!(record_buffer(&mut table, 2, &buf_b, 256), BufferBind::Changed);

    assert!(record_global_index(&mut table, 2, 0));
    assert!(!record_global_index(&mut table, 2, 0));
    assert!(record_global_index(&mut table, 2, 1));
    assert!(!record_global_index(&mut table, 2, 1));

    // After set*Bytes overwrote the slot, binding a buffer again must do a full
    // bind rather than an offset-only update.
    assert_eq!(record_buffer(&mut table, 2, &buf_b, 0), BufferBind::Changed);
}

#[test]
fn encode_native_and_signal_share_the_frames_command_buffer() {
    let device = Device::new(None).expect("Metal device");
    let mut gpu = MetalGpu::new(&device);
    let target = gpu
        .create_texture(&TextureDesc {
            label: "target",
            size: Size { width: 4, height: 4 },
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage { render_target: true, ..Default::default() },
            mipmapped: false,
            sample_count: 1,
        })
        .unwrap();
    let shared = device.device().newSharedEvent().expect("a shared event");
    let event = ProtocolObject::<dyn MTLEvent>::from_ref(&*shared);
    let committed_before = gpu.submitted;

    gpu.begin_pass(&PassDesc {
        label: "clear",
        color: Some(ColorAttachment::stored(target, LoadOp::Clear(Rgba::new(0.0, 0.0, 0.0, 1.0)))),
        depth_stencil: None,
    })
    .unwrap();
    gpu.end_pass().unwrap();
    gpu.encode_native(|_| {}).unwrap();
    gpu.signal_after_next_submit(event, 1);
    gpu.flush(Wait::UntilDone).unwrap();

    assert_eq!(gpu.submitted, committed_before + 1, "frame pass, overlay, and signal commit in one command buffer");
    assert_eq!(shared.signaledValue(), 1);
}

#[test]
fn dynamic_images_copy_a_subregion_in_row_order_and_release_after_gpu_use() {
    let device = Device::new(None).unwrap();
    let mut gpu = MetalGpu::new(&device);
    let size = Size::new(3, 2);
    let desc = TextureDesc {
        label: "image",
        size,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage { sampled: true, copy_src: true, ..Default::default() },
        mipmapped: false,
        sample_count: 1,
    };
    let src = gpu.create_texture(&desc).unwrap();
    let dst = gpu.create_texture(&desc).unwrap();
    let pixels = [0, 0, 0, 0, 50, 0, 0, 60, 0, 0, 80, 128, 0, 0, 0, 0, 0, 160, 0, 255, 1, 2, 3, 4];
    gpu.write_texture(src, TextureRegion::whole(size), &pixels).unwrap();
    let released = device.device().newSharedEvent().unwrap();
    let mut image = crate::MetalImage::new(&gpu.texture(src).unwrap().texture).unwrap();
    image.signal_release(&released, 7);
    let source = mln_gfx::gpu::GpuImage::new(image);
    let region = TextureRegion { x: 1, y: 0, size: Size::new(2, 2) };
    let mut copy = mln_gfx::gpu::TextureCopy { source: region, x: 2, y: 0 };
    assert!(gpu.write_texture_from_gpu(dst, &source, &[copy]).is_err());
    copy.x = 0;
    gpu.write_texture_from_gpu(dst, &source, &[copy]).unwrap();
    drop(source);
    assert_eq!(released.signaledValue(), 0);
    let read = gpu.read_texture(dst, TextureRegion::whole(region.size)).unwrap();
    let result = gpu.take_readback(read, Wait::UntilDone).unwrap().unwrap();
    assert_eq!(result, [&pixels[4..12], &pixels[16..24]].concat());
    gpu.flush(Wait::UntilDone).unwrap();
    assert_eq!(released.signaledValue(), 7);
}

#[test]
fn io_surface_image_copies_a_subregion_and_releases_after_gpu_use() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct ReleaseFlag(Arc<AtomicBool>);
    impl Drop for ReleaseFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let device = Device::new(None).unwrap();
    let mut gpu = MetalGpu::new(&device);
    let size = Size::new(3, 2);
    let (metal_image, surface) = crate::MetalImage::allocate_iosurface(device.device(), size).unwrap();
    let pixels: [u8; 24] = [0, 0, 0, 0, 50, 0, 0, 60, 0, 0, 80, 128, 0, 0, 0, 0, 0, 160, 0, 255, 1, 2, 3, 4];
    // Write known pixels directly into the IOSurface-backed MTLTexture.
    let region = objc2_metal::MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize { width: size.width as usize, height: size.height as usize, depth: 1 },
    };
    // SAFETY: `pixels` holds `size.width * size.height * 4` bytes matching `bytesPerRow = size.width * 4`.
    unsafe {
        metal_image.texture().replaceRegion_mipmapLevel_withBytes_bytesPerRow(
            region,
            0,
            NonNull::new_unchecked(pixels.as_ptr().cast_mut().cast()),
            size.width as usize * 4,
        );
    }
    drop(metal_image);

    let released = Arc::new(AtomicBool::new(false));
    let io_image = crate::IoSurfaceImage::new(&surface).unwrap();
    let source = mln_gfx::gpu::GpuImage::new(io_image).with_owner(Arc::new(ReleaseFlag(Arc::clone(&released))));

    let dst = gpu
        .create_texture(&TextureDesc {
            label: "dst",
            size: Size::new(2, 2),
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage { sampled: true, copy_src: true, ..Default::default() },
            mipmapped: false,
            sample_count: 1,
        })
        .unwrap();
    let copy = mln_gfx::gpu::TextureCopy { source: TextureRegion { x: 1, y: 0, size: Size::new(2, 2) }, x: 0, y: 0 };
    gpu.write_texture_from_gpu(dst, &source, &[copy]).unwrap();
    drop(source);
    assert!(!released.load(Ordering::Acquire));
    let read = gpu.read_texture(dst, TextureRegion::whole(Size::new(2, 2))).unwrap();
    let result = gpu.take_readback(read, Wait::UntilDone).unwrap().unwrap();
    assert_eq!(result, [&pixels[4..12], &pixels[16..24]].concat());
    gpu.flush(Wait::UntilDone).unwrap();
    assert!(released.load(Ordering::Acquire));
}

#[test]
fn fatal_command_buffer_errors_are_classified_as_device_loss() {
    // SAFETY: `MTLCommandBufferErrorDomain` is an immutable framework constant.
    let metal_domain = unsafe { MTLCommandBufferErrorDomain };
    let make_error = |domain: &NSString, code: usize| {
        // SAFETY: creating an NSError with a valid domain and no userInfo is sound.
        unsafe { NSError::errorWithDomain_code_userInfo(domain, code as isize, None) }
    };

    for code in [
        MTLCommandBufferError::NotPermitted,
        MTLCommandBufferError::PageFault,
        MTLCommandBufferError::AccessRevoked,
        MTLCommandBufferError::DeviceRemoved,
    ] {
        assert!(is_device_loss(&make_error(metal_domain, code.0)), "expected {code:?} to be device loss");
    }

    for code in [
        MTLCommandBufferError::None,
        MTLCommandBufferError::Internal,
        MTLCommandBufferError::Timeout,
        MTLCommandBufferError::OutOfMemory,
        MTLCommandBufferError::InvalidResource,
    ] {
        assert!(!is_device_loss(&make_error(metal_domain, code.0)), "expected {code:?} not to be device loss");
    }

    let other_domain = NSString::from_str("org.maplibre.test");
    assert!(!is_device_loss(&make_error(&other_domain, MTLCommandBufferError::DeviceRemoved.0)));
}

#[test]
fn transient_msaa_uses_memoryless_storage() {
    let device = Device::new(None).expect("Metal device");
    let mut gpu = MetalGpu::new(&device);
    let sample_count = gpu.caps().sample_counts.resolve(4);
    assert!(sample_count >= 2, "Metal device should support MSAA: {:?}", gpu.caps().sample_counts);

    let size = Size::new(16, 16);
    let is_tbdr = device.device().supportsFamily(MTLGPUFamily::Apple1);
    let transient = gpu
        .create_texture(&TextureDesc {
            label: "transient msaa",
            size,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage { render_target: true, transient: true, ..Default::default() },
            mipmapped: false,
            sample_count,
        })
        .unwrap();
    let backed = gpu
        .create_texture(&TextureDesc {
            label: "backed msaa",
            size,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage { render_target: true, ..Default::default() },
            mipmapped: false,
            sample_count,
        })
        .unwrap();

    let expected_transient = if is_tbdr { MTLStorageMode::Memoryless } else { MTLStorageMode::Private };
    assert_eq!(gpu.texture(transient).unwrap().texture.storageMode(), expected_transient);
    assert_eq!(gpu.texture(backed).unwrap().texture.storageMode(), MTLStorageMode::Private);
}
