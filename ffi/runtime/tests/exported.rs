// Rings of images that a session allocates and shares with the host: which
// kind a ring picks, and its frames as a host reads them. A backend that
// this build or machine lacks, or a device that exports no kind, skips its
// cases: Mesa's software drivers export dmabufs only through the kernel's
// udmabuf module.

#![expect(unsafe_code, reason = "the tests import the exported images through each backend's API")]

use mln_engine::map::MapMode;
use mln_runtime::{
    AcquiredFrame, AttachOptions, BackendType, ConsumerSync, DemandMode, DemandOrigin, Device, DmaBufFormat, ErrorKind,
    ExportKind, ExportKinds, ExportedImage, ExportedRing, FrameDemand, FrameDisposition, FrameTextureKind, GpuSync,
    LogicalExtent, Map, RenderTarget, Reply, Runtime, SyncKind, SyncKinds,
};
use mln_style::size::Size;

use crate::support::{Session, device_of, runtime, solid_map, start, wait};

const SIZE: Size = Size { width: 64, height: 48 };
const DEPTH: usize = 3;
const ABGR8888: u32 = u32::from_le_bytes(*b"AB24");
const LINEAR: u64 = 0;
const EVERY_KIND: [ExportKind; 5] = ExportKind::BY_PREFERENCE;

fn red_map(runtime: &Runtime) -> Map {
    solid_map(runtime, MapMode::Continuous, "#ff0000")
}

fn ring(kinds: &[ExportKind]) -> ExportedRing {
    ExportedRing {
        depth: DEPTH,
        kinds: ExportKinds::of(kinds),
        dma_buf_formats: vec![DmaBufFormat { fourcc: ABGR8888, modifier: LINEAR }],
        android_hardware_buffer_usage: 0,
        keep_depth: false,
    }
}

fn attach(
    map: &Map,
    ring: ExportedRing,
    device: Option<Device>,
    producer_sync_kinds: SyncKinds,
) -> Result<Session, mln_runtime::Error> {
    let options = AttachOptions::default();
    let (session, attached) =
        Session::attach(map, RenderTarget::Exported { size: SIZE, ring, device, producer_sync_kinds }, options)?;
    attached.wait()?;
    Ok(session)
}

/// Renders a forced frame and acquires it.
fn render_and_acquire(session: &Session, token: u64) -> AcquiredFrame {
    let result = session.frame(DemandMode::Force, token);
    assert_eq!(FrameDisposition::Rendered, result.disposition);
    session.acquire_frame().unwrap().expect("the rendered frame waits for the host")
}

/// Renders frames until one shows the map loaded with nothing left to draw,
/// and acquires it.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn render_loaded_and_acquire(session: &Session) -> AcquiredFrame {
    let result = session.frames_until(|result| {
        (result.mode == mln_engine::RenderMode::Full && !result.needs_repaint).then_some(result)
    });
    assert_eq!(FrameDisposition::Rendered, result.disposition);
    session.acquire_frame().unwrap().expect("the rendered frame waits for the host")
}

/// Detaches `session`, so that its map takes another.
#[expect(clippy::needless_pass_by_value, reason = "a detached session is done with")]
fn detach(session: Session) {
    wait(|r| session.detach_target(r));
}

/// The backends, in the order that `Device::new` tries them.
const BACKENDS: [BackendType; 5] =
    [BackendType::Vulkan, BackendType::D3D12, BackendType::OpenGL, BackendType::Metal, BackendType::WebGPU];

fn exported_image(frame: &AcquiredFrame) -> (Size, ExportedImage) {
    let texture = frame.texture().expect("an exported frame has its image");
    match &texture.kind {
        FrameTextureKind::Exported(image) => (Size::new(texture.size.width, texture.size.height), image.clone()),
        other => panic!("an exported frame has no {other:?}"),
    }
}

#[test]
fn a_ring_takes_the_first_kind_that_its_device_exports() {
    for backend in BACKENDS {
        let Some(device) = device_of(backend) else { continue };
        let exported = device.export_kinds();
        // Only an opaque file descriptor carries a frame's depth across APIs:
        // an IOSurface, a dmabuf or a hardware buffer holds no depth format.
        let depth = device.depth_export_kinds();
        assert!(depth.iter().all(|kind| kind == ExportKind::OpaqueFd && exported.contains(kind)), "{backend:?}");
        let runtime = runtime();
        let map = red_map(&runtime);
        let Some(best) = exported.iter().next() else {
            let error = attach(&map, ring(&EVERY_KIND), Some(device), SyncKinds::NONE).unwrap_err();
            assert_eq!(ErrorKind::Unsupported, error.kind, "{backend:?}");
            continue;
        };
        let session = attach(&map, ring(&EVERY_KIND), Some(device.clone()), SyncKinds::NONE).unwrap();
        let capabilities = session.render_capabilities().unwrap();
        assert_eq!(Some(best), capabilities.export_kind, "{backend:?}");
        assert_eq!(DEPTH as u32, capabilities.texture_ring_depth);
        assert!(capabilities.frame_acquisition && !capabilities.readback && !capabilities.presentation);
        detach(session);
        // Each kind alone, and the host's order of them doesn't matter.
        for kind in exported.iter() {
            let session = attach(&map, ring(&[kind]), Some(device.clone()), SyncKinds::NONE).unwrap();
            assert_eq!(Some(kind), session.render_capabilities().unwrap().export_kind, "{backend:?}");
            detach(session);
        }
        let mut reversed = EVERY_KIND;
        reversed.reverse();
        let session = attach(&map, ring(&reversed), Some(device.clone()), SyncKinds::NONE).unwrap();
        assert_eq!(Some(best), session.render_capabilities().unwrap().export_kind, "{backend:?}");
        detach(session);
        // No kind that the device exports.
        let others: Vec<ExportKind> = EVERY_KIND.into_iter().filter(|kind| !exported.contains(*kind)).collect();
        let error = attach(&map, ring(&others), Some(device), SyncKinds::NONE).unwrap_err();
        assert_eq!(ErrorKind::Unsupported, error.kind, "{backend:?}");
    }
}

#[test]
fn a_ring_without_a_device_renders_on_one_that_exports_its_kind() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let exporting = BACKENDS
        .into_iter()
        .filter_map(device_of)
        .find_map(|device| device.export_kinds().iter().next().map(|kind| (device.backend(), kind)));
    if let Some((_, kind)) = exporting {
        let session = attach(&map, ring(&[kind]), None, SyncKinds::NONE).unwrap();
        assert_eq!(Some(kind), session.render_capabilities().unwrap().export_kind);
        let frame = render_and_acquire(&session, 1);
        assert_eq!(SIZE, exported_image(&frame).0);
    } else if crate::support::selected_backend().is_none() {
        let error = attach(&map, ring(&EVERY_KIND), None, SyncKinds::NONE).unwrap_err();
        assert_eq!(ErrorKind::Unsupported, error.kind);
    }
}

#[test]
fn an_exported_ring_rejects_what_it_cannot_take() {
    let runtime = runtime();
    let map = red_map(&runtime);
    let mut empty = ring(&EVERY_KIND);
    empty.depth = 0;
    assert_eq!(ErrorKind::InvalidArgument, attach(&map, empty, None, SyncKinds::NONE).unwrap_err().kind);
    assert_eq!(ErrorKind::InvalidArgument, attach(&map, ring(&[]), None, SyncKinds::NONE).unwrap_err().kind);
    let Some((device, kind)) = BACKENDS
        .into_iter()
        .filter_map(device_of)
        .find_map(|device| device.export_kinds().iter().next().map(|kind| (device, kind)))
    else {
        eprintln!("skipped: no device exports a ring");
        return;
    };
    let session = attach(&map, ring(&[kind]), Some(device), SyncKinds::NONE).unwrap();
    let mut deeper = ring(&[kind]);
    deeper.depth += 1;
    assert_eq!(ErrorKind::InvalidArgument, session.set_exported(SIZE, &deeper, Reply::ignore()).unwrap_err().kind);
    let others: Vec<ExportKind> = EVERY_KIND.into_iter().filter(|other| *other != kind).collect();
    assert_eq!(
        ErrorKind::InvalidArgument,
        session.set_exported(SIZE, &ring(&others), Reply::ignore()).unwrap_err().kind
    );
    let held = render_and_acquire(&session, 1);
    assert_eq!(ErrorKind::InvalidState, session.release_target(Reply::ignore()).unwrap_err().kind);
    assert_eq!(ErrorKind::InvalidState, session.set_exported(SIZE, &ring(&[kind]), Reply::ignore()).unwrap_err().kind);
    drop(held);
}

#[test]
fn a_released_exported_ring_renders_nothing_until_it_gets_images_again() {
    let runtime = runtime();
    let larger = Size::new(SIZE.width * 2, SIZE.height);
    for kind in EVERY_KIND {
        for (backend, session) in sessions_exporting(&runtime, kind, SyncKinds::NONE) {
            drop(render_and_acquire(&session, 1));
            assert_eq!(None, wait(|r| session.release_target(r)), "{backend:?} {kind:?}");
            assert!(!session.render_snapshot().unwrap().unwrap().has_target, "{backend:?} {kind:?}");
            let result = session.frame(DemandMode::Force, 2);
            assert_eq!(FrameDisposition::TargetNotReady, result.disposition, "{backend:?} {kind:?}");
            // A resize while released sizes the map alone.
            resize(&session, larger);
            assert!(!session.render_snapshot().unwrap().unwrap().has_target, "{backend:?} {kind:?}");
            wait(|r| session.set_exported(larger, &ring(&[kind]), r));
            assert!(session.render_snapshot().unwrap().unwrap().has_target, "{backend:?} {kind:?}");
            for token in 3..3 + DEPTH as u64 {
                let frame = render_and_acquire(&session, token);
                assert_eq!(larger, exported_image(&frame).0, "{backend:?} {kind:?}");
            }
        }
    }
}

/// Sessions of red maps whose devices export `kind`, one for each backend
/// that does.
fn sessions_exporting(runtime: &Runtime, kind: ExportKind, producer: SyncKinds) -> Vec<(BackendType, Session)> {
    BACKENDS
        .into_iter()
        .filter_map(device_of)
        .filter(|device| {
            let exports = device.export_kinds().contains(kind);
            if !exports {
                eprintln!("skipped: the {:?} device exports no {kind:?}", device.backend());
            }
            exports
        })
        .map(|device| (device.backend(), attach(&red_map(runtime), ring(&[kind]), Some(device), producer).unwrap()))
        .collect()
}

/// Resizes the session's ring to `size` logical pixels.
fn resize(map: &Map, size: Size) {
    let scale_factor = map.render_snapshot().unwrap().unwrap().extent.scale_factor;
    wait(|r| map.resize(LogicalExtent { size, scale_factor }, r));
}

#[test]
fn a_new_demand_supersedes_one_waiting_for_a_free_slot() {
    let runtime = runtime();
    for kind in EVERY_KIND {
        for (_, session) in sessions_exporting(&runtime, kind, SyncKinds::NONE) {
            let _held: Vec<_> = (0..DEPTH as u64).map(|token| render_and_acquire(&session, token)).collect();
            wait(|r| session.request_repaint(r));
            session.demand_frame(FrameDemand::new(DemandMode::IfChanged, 10)).unwrap();
            session.demand_frame(FrameDemand::new(DemandMode::IfChanged, 11)).unwrap();
            wait(|r| session.render_barrier(r));
            let results = session.take_results(2);
            assert_eq!(
                (DemandOrigin::Host(10), FrameDisposition::Superseded),
                (results[0].origin, results[0].disposition)
            );
            assert_eq!(
                (DemandOrigin::Host(11), FrameDisposition::NoUpdate),
                (results[1].origin, results[1].disposition)
            );
        }
    }
}

#[test]
fn a_frame_waiting_for_a_free_slot_draws_into_the_replacement_ring() {
    let runtime = runtime();
    let larger = Size::new(SIZE.width * 2, SIZE.height);
    for kind in EVERY_KIND {
        for (backend, session) in sessions_exporting(&runtime, kind, SyncKinds::NONE) {
            let held: Vec<_> = (0..DEPTH as u64).map(|token| render_and_acquire(&session, token)).collect();
            session.demand_frame(FrameDemand::new(DemandMode::Force, DEPTH as u64)).unwrap();

            // Queue the replacement before the worker can reuse a returned slot.
            let (open, gate) = std::sync::mpsc::channel::<()>();
            session
                .camera(Reply::callback(move |_| {
                    let _ = gate.recv();
                }))
                .unwrap();
            drop(held);
            let replaced = start(|r| session.set_exported(larger, &ring(&[kind]), r));
            open.send(()).unwrap();
            replaced.wait().unwrap();

            let result = session.take_one();
            assert_eq!(FrameDisposition::Rendered, result.disposition, "{backend:?} {kind:?}");
            assert_eq!(session.render_snapshot().unwrap().unwrap().generation, result.generation);
            let frame = session.acquire_frame().unwrap().expect("a frame in the new ring");
            assert_eq!(larger, exported_image(&frame).0);
        }
    }
}

#[test]
fn a_held_frame_keeps_its_image_across_a_resize() {
    let runtime = runtime();
    let swapped = Size::new(SIZE.height, SIZE.width);
    for kind in EVERY_KIND {
        for (backend, session) in sessions_exporting(&runtime, kind, SyncKinds::NONE) {
            resize(&session, SIZE);
            let held = render_and_acquire(&session, 1);
            let (size, image) = exported_image(&held);
            assert_eq!(SIZE, size, "{backend:?} {kind:?}");
            resize(&session, swapped);
            // The other slots render at the new size while the host holds
            // the first.
            for token in 2..2 + DEPTH as u64 {
                let next = render_and_acquire(&session, token);
                assert_ne!(held.slot(), next.slot());
                assert_eq!(swapped, exported_image(&next).0, "{backend:?} {kind:?}");
                drop(next);
            }
            assert_eq!((SIZE, image), exported_image(&held), "{backend:?} {kind:?}");
            #[cfg(target_os = "linux")]
            if kind == ExportKind::DmaBuf {
                assert_eq!(linux::RED, linux::dma_buf_center(&held), "{backend:?}");
            }
            // Dropping the frame gives it back: its slot renders at the new
            // size.
            let slot = held.slot();
            drop(held);
            let mut reached = false;
            for token in 10..10 + 2 * DEPTH as u64 {
                let next = render_and_acquire(&session, token);
                assert_eq!(swapped, exported_image(&next).0);
                reached |= next.slot() == slot;
            }
            assert!(reached, "{backend:?} {kind:?}: the given back slot renders again");
        }
    }
}

#[test]
fn dropped_and_released_frames_free_their_slots() {
    let runtime = runtime();
    for kind in EVERY_KIND {
        for (backend, session) in sessions_exporting(&runtime, kind, SyncKinds::NONE) {
            let capabilities = session.render_capabilities().unwrap();
            assert_eq!(Some(SyncKind::CpuComplete), capabilities.producer_sync_kind, "{backend:?} {kind:?}");
            assert!(capabilities.consumer_sync_kinds.contains(SyncKind::CpuComplete));
            for token in 1..=3 * DEPTH as u64 {
                let frame = render_and_acquire(&session, token);
                assert_eq!(GpuSync::of(SyncKind::CpuComplete), frame.producer_sync());
                if token % 2 == 0 {
                    drop(frame);
                } else {
                    frame.release(ConsumerSync::of(GpuSync::of(SyncKind::CpuComplete))).unwrap();
                }
            }
        }
    }
}

/// A resize to the size the ring has keeps its images, so a slot whose
/// frame the host discarded stays out of use: the host may still read it.
#[test]
fn a_resize_to_the_same_size_keeps_a_discarded_slot_out_of_use() {
    let runtime = runtime();
    for kind in EVERY_KIND {
        for (backend, session) in sessions_exporting(&runtime, kind, SyncKinds::NONE) {
            let discarded = render_and_acquire(&session, 1);
            let slot = discarded.slot();
            discarded.discard();
            resize(&session, SIZE);
            for token in 2..2 + 2 * DEPTH as u64 {
                let frame = render_and_acquire(&session, token);
                assert_ne!(slot, frame.slot(), "{backend:?} {kind:?}: the discarded slot renders again");
            }
        }
    }
}

/// Frames that the host held across a resize are of the old images: giving
/// them up quarantines none of the new ones.
#[test]
fn discarding_frames_held_across_a_resize_frees_their_slots() {
    let runtime = runtime();
    let swapped = Size::new(SIZE.height, SIZE.width);
    for kind in EVERY_KIND {
        for (backend, session) in sessions_exporting(&runtime, kind, SyncKinds::NONE) {
            let held: Vec<AcquiredFrame> =
                (1..=DEPTH as u64).map(|token| render_and_acquire(&session, token)).collect();
            resize(&session, swapped);
            for frame in held {
                frame.discard();
            }
            // The host keeps each new frame, so each renders into another
            // slot.
            let kept: Vec<AcquiredFrame> =
                (10..10 + DEPTH as u64).map(|token| render_and_acquire(&session, token)).collect();
            let mut slots: Vec<usize> = kept.iter().map(AcquiredFrame::slot).collect();
            assert!(kept.iter().all(|frame| exported_image(frame).0 == swapped), "{backend:?} {kind:?}");
            slots.sort_unstable();
            assert_eq!((0..DEPTH).collect::<Vec<_>>(), slots, "{backend:?} {kind:?}: every slot renders again");
        }
    }
}

/// A ring that can't make images of a new size fails its session, rather
/// than drawing the resized map into the images of the old size. Mesa's
/// software drivers share dmabufs through udmabuf, which takes 64 MiB at
/// most by default, so a large resize fails there; elsewhere it may not.
#[test]
fn a_resize_that_makes_no_images_fails_the_session() {
    let runtime = runtime();
    let huge = Size::new(6000, 6000);
    for (backend, session) in sessions_exporting(&runtime, ExportKind::DmaBuf, SyncKinds::NONE) {
        if backend != BackendType::OpenGL {
            continue;
        }
        let scale_factor = session.render_snapshot().unwrap().unwrap().extent.scale_factor;
        let resized = start(|r| session.resize(LogicalExtent { size: huge, scale_factor }, r));
        let Err(error) = resized.wait() else {
            eprintln!("skipped: the {backend:?} ring makes buffers of {huge:?}");
            continue;
        };
        eprintln!("the resize failed: {error}");
        let snapshot = session.render_snapshot().unwrap().unwrap();
        assert_eq!(mln_runtime::RenderSessionState::Failed, snapshot.state, "{backend:?}");
        assert!(snapshot.failure.is_some());
    }
}

/// A wrap of the host's device offers sync files, D3D12 fences and exports
/// only through the extensions that the host lists, since Vulkan can't say
/// which it enabled.
#[cfg(has_vulkan)]
#[test]
fn a_wrapped_device_exports_through_the_extensions_that_the_host_lists() {
    let Some(Device::Vulkan(library)) = device_of(BackendType::Vulkan) else { return };
    let features = library.enabled_features();
    let unlisted = wrap_library_device(&library, Vec::new(), features);
    assert_eq!(ExportKinds::NONE, unlisted.export_kinds());
    let sync = unlisted.sync_kinds();
    for kind in [SyncKind::SyncFd, SyncKind::D3d12Fence] {
        assert!(!sync.producer.contains(kind) && !sync.consumer.contains(kind), "{kind:?}");
    }
    let listed = wrap_library_device(&library, library.enabled_extensions().to_vec(), features);
    assert_eq!(library.export_kinds(), listed.export_kinds());
    assert_eq!(library.sync_kinds(), listed.sync_kinds());
}

/// A wrap of the host's device uses only the features that the host reports,
/// since Vulkan can't say which it enabled either.
#[cfg(has_vulkan)]
#[test]
fn a_wrapped_device_uses_only_the_features_that_the_host_reports() {
    let Some(Device::Vulkan(library)) = device_of(BackendType::Vulkan) else { return };
    let extensions = library.enabled_extensions().to_vec();
    let unreported = wrap_library_device(&library, extensions.clone(), mln_vulkan::EnabledFeatures::default());
    let features = unreported.enabled_features();
    assert_eq!(features.features.sampler_anisotropy, mln_vulkan::ash::vk::FALSE);
    assert_eq!(features.features.wide_lines, mln_vulkan::ash::vk::FALSE);
    assert!(!features.timeline_semaphore);
    let sync = unreported.sync_kinds();
    for kind in [SyncKind::VulkanTimelineSemaphore, SyncKind::D3d12Fence, SyncKind::MetalSharedEvent] {
        assert!(!sync.producer.contains(kind) && !sync.consumer.contains(kind), "{kind:?}");
    }
    let reported = wrap_library_device(&library, extensions, library.enabled_features());
    let features = reported.enabled_features();
    let expected = library.enabled_features();
    assert_eq!(features.features.sampler_anisotropy, expected.features.sampler_anisotropy);
    assert_eq!(features.features.wide_lines, expected.features.wide_lines);
    assert_eq!(features.timeline_semaphore, expected.timeline_semaphore);
    assert_eq!(library.sync_kinds(), reported.sync_kinds());
}

/// The library's Vulkan device, wrapped again as a host's device with
/// `enabled_extensions` and `enabled_features`.
#[cfg(has_vulkan)]
fn wrap_library_device(
    library: &mln_vulkan::Device,
    enabled_extensions: Vec<std::ffi::CString>,
    enabled_features: mln_vulkan::EnabledFeatures,
) -> mln_vulkan::Device {
    let raw = library.raw();
    let host = mln_vulkan::HostDevice {
        get_instance_proc_addr: Some(raw.get_instance_proc_addr),
        get_device_proc_addr: Some(raw.get_device_proc_addr),
        instance: raw.instance,
        physical_device: raw.physical_device,
        device: raw.device,
        queue_family_index: raw.queue_family_index,
        queue: raw.queue,
        queue_lock: None,
        enabled_extensions,
        enabled_features,
    };
    // SAFETY: the library device's live handles, which outlive the wrap.
    unsafe { mln_vulkan::Device::from_raw(host) }.unwrap()
}

#[cfg(target_os = "linux")]
mod linux {
    use std::os::fd::AsRawFd as _;

    use super::*;

    pub(super) const RED: [u8; 4] = [255, 0, 0, 255];

    /// The center pixel of a frame's linear ABGR8888 dmabuf, which it maps.
    pub(super) fn dma_buf_center(frame: &AcquiredFrame) -> [u8; 4] {
        let (size, image) = exported_image(frame);
        let ExportedImage::DmaBuf { fourcc, modifier, planes } = image else { panic!("the frame has no dmabuf") };
        assert_eq!((ABGR8888, LINEAR, 1), (fourcc, modifier, planes.len()));
        let plane = &planes[0];
        let borrowed = frame.dma_buf_plane_fd(0).expect("dmabuf plane 0 fd");
        assert_eq!(borrowed.as_raw_fd(), plane.fd.as_raw());
        assert!(frame.dma_buf_plane_fd(1).is_none());
        assert!(frame.opaque_fd().is_none());
        assert!(plane.stride >= size.width * 4);
        let length = plane.offset as usize + plane.stride as usize * size.height as usize;
        // SAFETY: a read-only shared mapping of the session's live dmabuf,
        // which the frame keeps, unmapped below.
        unsafe {
            let data =
                libc::mmap(std::ptr::null_mut(), length, libc::PROT_READ, libc::MAP_SHARED, plane.fd.as_raw(), 0);
            assert_ne!(libc::MAP_FAILED, data, "the dmabuf maps");
            let offset = plane.offset as usize
                + (size.height / 2) as usize * plane.stride as usize
                + (size.width / 2) as usize * 4;
            let mut pixel = [0u8; 4];
            std::ptr::copy_nonoverlapping(data.cast::<u8>().add(offset), pixel.as_mut_ptr(), 4);
            libc::munmap(data, length);
            pixel
        }
    }

    /// Waits for a frame's producer sync file, if it has one.
    fn wait_for_producer(frame: &AcquiredFrame) {
        let sync = frame.producer_sync();
        if sync.kind != SyncKind::SyncFd || (sync.handle as i64) < 0 {
            return;
        }
        let mut waiting = libc::pollfd { fd: sync.handle as i32, events: libc::POLLIN, revents: 0 };
        // SAFETY: a poll of the frame's live sync file.
        assert_eq!(1, unsafe { libc::poll(&raw mut waiting, 1, 10_000) }, "the frame's sync file signals");
    }

    #[test]
    fn a_dma_buf_ring_renders_into_buffers_that_the_host_maps() {
        let runtime = runtime();
        let producer = SyncKinds::of(&[SyncKind::SyncFd, SyncKind::CpuComplete]);
        for (backend, session) in sessions_exporting(&runtime, ExportKind::DmaBuf, producer) {
            let capabilities = session.render_capabilities().unwrap();
            assert_eq!(Some(ExportKind::DmaBuf), capabilities.export_kind);
            for token in 1..=2 * DEPTH as u64 {
                let frame = render_and_acquire(&session, token);
                assert_eq!(capabilities.producer_sync_kind, Some(frame.producer_sync().kind));
                wait_for_producer(&frame);
                assert_eq!(RED, dma_buf_center(&frame), "{backend:?}");
                // A host that takes sync files hands back one of its own:
                // here a copy of the frame's, which has signaled.
                let sync = frame.producer_sync();
                if frame.accepts(SyncKind::SyncFd) && sync.kind == SyncKind::SyncFd && (sync.handle as i64) >= 0 {
                    let sync_fd = frame.producer_sync_fd().expect("producer sync fd");
                    assert_eq!(sync_fd.as_raw_fd() as u64, sync.handle);
                    let copy = sync_fd.try_clone_to_owned().unwrap();
                    let handle = copy.as_raw_fd() as u64;
                    let consumer = ConsumerSync {
                        sync: GpuSync { kind: SyncKind::SyncFd, handle, value: 0 },
                        sync_file: Some(copy),
                    };
                    frame.release(consumer).map_err(|(_, _, error)| error).unwrap();
                } else {
                    frame.release(ConsumerSync::of(GpuSync::of(SyncKind::CpuComplete))).unwrap();
                }
            }
        }
    }

    #[test]
    fn borrowed_fds_remain_valid_after_session_dispose() {
        let runtime = runtime();
        let producer = SyncKinds::of(&[SyncKind::SyncFd, SyncKind::CpuComplete]);
        for kind in [ExportKind::DmaBuf, ExportKind::OpaqueFd] {
            for (backend, session) in sessions_exporting(&runtime, kind, producer) {
                let frame = render_and_acquire(&session, 1);
                let sync = frame.producer_sync();
                let expected_sync_fd =
                    (sync.kind == SyncKind::SyncFd && (sync.handle as i64) >= 0).then_some(sync.handle as i32);
                // Dispose the map/target without an open FrameView so the core worker tears down
                // and drops the backend target's own fd references before we check the frame.
                wait(|r| session.dispose(r));
                assert!(!frame.session_live(), "{backend:?} {kind:?}");
                let borrowed = if kind == ExportKind::DmaBuf {
                    frame.dma_buf_plane_fd(0).expect("dmabuf plane 0 fd")
                } else {
                    frame.opaque_fd().expect("opaque fd")
                };
                assert!(borrowed.try_clone_to_owned().is_ok(), "{backend:?} {kind:?}");
                if let Some(raw_sync) = expected_sync_fd {
                    let sync_fd = frame.producer_sync_fd().expect("producer sync fd");
                    assert_eq!(sync_fd.as_raw_fd(), raw_sync, "{backend:?} {kind:?}");
                    assert!(sync_fd.try_clone_to_owned().is_ok(), "{backend:?} {kind:?}");
                }
            }
        }
    }

    /// The pixel of a frame's linear ABGR8888 dmabuf at `x`, `y` from its
    /// first row.
    fn dma_buf_pixel(frame: &AcquiredFrame, x: u32, y: u32) -> [u8; 4] {
        let (size, image) = exported_image(frame);
        let ExportedImage::DmaBuf { planes, .. } = image else { panic!("the frame has no dmabuf") };
        let plane = &planes[0];
        let length = plane.offset as usize + plane.stride as usize * size.height as usize;
        // SAFETY: as in dma_buf_center.
        unsafe {
            let data =
                libc::mmap(std::ptr::null_mut(), length, libc::PROT_READ, libc::MAP_SHARED, plane.fd.as_raw(), 0);
            assert_ne!(libc::MAP_FAILED, data, "the dmabuf maps");
            let offset = plane.offset as usize + y as usize * plane.stride as usize + x as usize * 4;
            let mut pixel = [0u8; 4];
            std::ptr::copy_nonoverlapping(data.cast::<u8>().add(offset), pixel.as_mut_ptr(), 4);
            libc::munmap(data, length);
            pixel
        }
    }

    /// A dmabuf's readers, such as a compositor, take its first row as the
    /// top of the image: the map's north.
    #[test]
    fn a_dma_buf_starts_at_the_top_of_the_map() {
        let runtime = runtime();
        let north = r##"{"version":8,"transition":{"duration":0,"delay":0},"sources":{"north":{"type":"geojson","data":{"type":"Polygon","coordinates":[[[-180,0],[180,0],[180,85],[-180,85],[-180,0]]]}}},"layers":[{"id":"bg","type":"background","paint":{"background-color":"#ff0000"}},{"id":"north","type":"fill","source":"north","paint":{"fill-color":"#0000ff","fill-antialias":false}}]}"##;
        for (backend, session) in sessions_exporting(&runtime, ExportKind::DmaBuf, SyncKinds::NONE) {
            let map = session_map(&runtime, north);
            drop(session);
            let device = device_of(backend).unwrap();
            let session = attach(&map, ring(&[ExportKind::DmaBuf]), Some(device), SyncKinds::NONE).unwrap();
            // The fill loads after the first frame.
            let frame = render_loaded_and_acquire(&session);
            assert_eq!([0, 0, 255, 255], dma_buf_pixel(&frame, SIZE.width / 2, SIZE.height / 4), "{backend:?}");
            assert_eq!(RED, dma_buf_pixel(&frame, SIZE.width / 2, SIZE.height * 3 / 4), "{backend:?}");
        }
    }

    fn session_map(runtime: &Runtime, style: &str) -> Map {
        let options = mln_runtime::MapOptions {
            map: mln_engine::map::MapOptions { size: SIZE, map_mode: MapMode::Continuous, ..Default::default() },
            ..Default::default()
        };
        let map = crate::support::map_with(runtime, options);
        wait(|r| map.set_style_json(style.to_owned(), r));
        map
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn an_opaque_fd_imports_into_another_device_of_the_driver() {
        use mln_vulkan::ash::{self, vk};

        let runtime = runtime();
        let map = red_map(&runtime);
        let Some(Device::Vulkan(library)) = device_of(BackendType::Vulkan) else { return };
        if !library.export_kinds().contains(ExportKind::OpaqueFd) {
            eprintln!("skipped: the Vulkan device exports no opaque file descriptor");
            return;
        }
        let raw = library.raw();
        #[expect(clippy::redundant_clone, reason = "the library outlives the session")]
        let session =
            attach(&map, ring(&[ExportKind::OpaqueFd]), Some(Device::Vulkan(library.clone())), SyncKinds::NONE)
                .unwrap();
        let frame = render_and_acquire(&session, 1);
        let (size, image) = exported_image(&frame);
        let ExportedImage::OpaqueFd { fd, allocation_size, dedicated, format } = image else {
            panic!("the frame has no opaque file descriptor")
        };
        assert_eq!(frame.opaque_fd().expect("opaque fd").as_raw_fd(), fd.as_raw());
        assert!(frame.dma_buf_plane_fd(0).is_none());
        assert_eq!(vk::Format::R8G8B8A8_UNORM.as_raw() as u32, format);

        // SAFETY: a second device on the library device's GPU, made, used
        // and destroyed here, which imports a copy of the frame's memory
        // while the frame keeps it.
        unsafe {
            let entry =
                ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: raw.get_instance_proc_addr });
            let instance = ash::Instance::load(entry.static_fn(), raw.instance);
            let family = raw.queue_family_index;
            let priorities = [1.0];
            let queues =
                [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities)];
            let extensions = [ash::khr::external_memory_fd::NAME.as_ptr()];
            let device = instance
                .create_device(
                    raw.physical_device,
                    &vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&extensions),
                    None,
                )
                .unwrap();
            let queue = device.get_device_queue(family, 0);
            let mut external =
                vk::ExternalMemoryImageCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
            let image = device
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(vk::Format::R8G8B8A8_UNORM)
                        .extent(vk::Extent3D { width: size.width, height: size.height, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(
                            vk::ImageUsageFlags::COLOR_ATTACHMENT
                                | vk::ImageUsageFlags::SAMPLED
                                | vk::ImageUsageFlags::TRANSFER_SRC,
                        )
                        .sharing_mode(vk::SharingMode::EXCLUSIVE)
                        .initial_layout(vk::ImageLayout::UNDEFINED)
                        .push_next(&mut external),
                    None,
                )
                .unwrap();
            let requirements = device.get_image_memory_requirements(image);
            assert!(requirements.size <= allocation_size);
            let types = instance.get_physical_device_memory_properties(raw.physical_device);
            let pick = |wanted: vk::MemoryPropertyFlags, bits: u32| {
                (0..types.memory_type_count)
                    .find(|&index| {
                        bits & (1 << index) != 0 && types.memory_types[index as usize].property_flags.contains(wanted)
                    })
                    .unwrap()
            };
            // An import takes the descriptor, so it takes a copy.
            let copy = std::os::fd::AsFd::as_fd(&fd).try_clone_to_owned().unwrap();
            let mut import = vk::ImportMemoryFdInfoKHR::default()
                .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD)
                .fd(copy.as_raw_fd());
            let mut own = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let mut allocate = vk::MemoryAllocateInfo::default()
                .allocation_size(allocation_size)
                .memory_type_index(pick(vk::MemoryPropertyFlags::empty(), requirements.memory_type_bits))
                .push_next(&mut import);
            if dedicated {
                allocate = allocate.push_next(&mut own);
            }
            let memory = device.allocate_memory(&allocate, None).unwrap();
            // Vulkan owns the descriptor once the import succeeds.
            std::mem::forget(copy);
            device.bind_image_memory(image, memory, 0).unwrap();

            let bytes = u64::from(size.width) * u64::from(size.height) * 4;
            let buffer = device
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(bytes).usage(vk::BufferUsageFlags::TRANSFER_DST),
                    None,
                )
                .unwrap();
            let buffer_requirements = device.get_buffer_memory_requirements(buffer);
            let buffer_memory = device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default().allocation_size(buffer_requirements.size).memory_type_index(
                        pick(
                            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                            buffer_requirements.memory_type_bits,
                        ),
                    ),
                    None,
                )
                .unwrap();
            device.bind_buffer_memory(buffer, buffer_memory, 0).unwrap();

            let pool = device
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None)
                .unwrap();
            let commands = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
                )
                .unwrap()[0];
            device.begin_command_buffer(commands, &vk::CommandBufferBeginInfo::default()).unwrap();
            let color = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            // The frame left the image in GENERAL, released to the external
            // queue family: acquire it here.
            let acquire = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                .dst_queue_family_index(family)
                .image(image)
                .subresource_range(color);
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[acquire],
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width: size.width, height: size.height, depth: 1 });
            device.cmd_copy_image_to_buffer(commands, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &[region]);
            device.end_command_buffer(commands).unwrap();
            let submits = [vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&commands))];
            device.queue_submit(queue, &submits, vk::Fence::null()).unwrap();
            device.queue_wait_idle(queue).unwrap();

            let data = device.map_memory(buffer_memory, 0, bytes, vk::MemoryMapFlags::empty()).unwrap().cast::<u8>();
            let offset = ((size.height / 2 * size.width + size.width / 2) * 4) as usize;
            let mut pixel = [0u8; 4];
            std::ptr::copy_nonoverlapping(data.add(offset), pixel.as_mut_ptr(), 4);
            device.unmap_memory(buffer_memory);
            assert_eq!(RED, pixel);

            device.destroy_command_pool(pool, None);
            device.destroy_buffer(buffer, None);
            device.free_memory(buffer_memory, None);
            device.destroy_image(image, None);
            device.free_memory(memory, None);
            device.destroy_device(None);
        }
        drop(frame);
    }
}

#[cfg(all(windows, any(feature = "vulkan", feature = "d3d12", feature = "gl")))]
mod win32 {
    use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, HANDLE, HMODULE, LUID};
    use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_FLAG, D3D11_FENCE_FLAG_SHARED, D3D11_MAP_READ,
        D3D11_MAPPED_SUBRESOURCE, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING, D3D11CreateDevice,
        ID3D11Device, ID3D11Device5, ID3D11DeviceContext, ID3D11DeviceContext4, ID3D11Fence, ID3D11Texture2D,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
    use windows::core::{Interface as _, PCWSTR};

    use super::*;

    /// Red, as a B8G8R8A8 texture holds it.
    const BGRA_RED: [u8; 4] = [0, 0, 255, 255];

    /// The library's devices that share DXGI textures, each with its GPU's
    /// LUID: Vulkan's, which makes them with D3D11, and D3D12's.
    fn dxgi_devices() -> Vec<(Device, [u8; 8])> {
        let mut devices = Vec::new();
        #[cfg(feature = "vulkan")]
        if let Some(device @ Device::Vulkan(_)) = device_of(BackendType::Vulkan) {
            if device.export_kinds().contains(ExportKind::DxgiSharedHandle) {
                let Device::Vulkan(library) = device else { unreachable!() };
                let luid = vulkan_luid(&library);
                devices.push((Device::Vulkan(library), luid));
            } else {
                eprintln!("skipped: the {:?} device shares no DXGI textures", device.backend());
            }
        }
        #[cfg(feature = "d3d12")]
        if let Some(device @ Device::D3d12(_)) = device_of(BackendType::D3D12) {
            if device.export_kinds().contains(ExportKind::DxgiSharedHandle) {
                let Device::D3d12(library) = device else { unreachable!() };
                let luid = library.adapter_luid();
                devices.push((Device::D3d12(library), luid));
            } else {
                eprintln!("skipped: the {:?} device shares no DXGI textures", device.backend());
            }
        }
        #[cfg(feature = "gl")]
        if let Some(device @ Device::Gl(_)) = device_of(BackendType::OpenGL) {
            if device.export_kinds().contains(ExportKind::DxgiSharedHandle) {
                let Device::Gl(library) = device else { unreachable!() };
                let luid = library.adapter_luid().expect("a DXGI-exporting WGL device reports its LUID");
                devices.push((Device::Gl(library), luid));
            } else {
                eprintln!("skipped: the {:?} device shares no DXGI textures", device.backend());
            }
        }
        devices
    }

    /// The LUID of `library`'s GPU.
    #[cfg(feature = "vulkan")]
    fn vulkan_luid(library: &mln_vulkan::Device) -> [u8; 8] {
        use mln_vulkan::ash::{self, vk};
        let raw = library.raw();
        let mut ids = vk::PhysicalDeviceIDProperties::default();
        // SAFETY: plain queries of the library device's live GPU.
        unsafe {
            let entry =
                ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: raw.get_instance_proc_addr });
            let instance = ash::Instance::load(entry.static_fn(), raw.instance);
            let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut ids);
            instance.get_physical_device_properties2(raw.physical_device, &mut properties);
            assert_eq!(vk::TRUE, ids.device_luid_valid);
        }
        ids.device_luid
    }

    /// A D3D11 device on the adapter of `luid`, as a host makes one to open
    /// the ring's textures.
    fn host_device(luid: [u8; 8]) -> (ID3D11Device5, ID3D11DeviceContext4) {
        // SAFETY: D3D11 calls whose out pointers they fill.
        unsafe {
            let [l0, l1, l2, l3, h0, h1, h2, h3] = luid;
            let luid =
                LUID { LowPart: u32::from_ne_bytes([l0, l1, l2, l3]), HighPart: i32::from_ne_bytes([h0, h1, h2, h3]) };
            let factory: IDXGIFactory4 = CreateDXGIFactory1().unwrap();
            let adapter: IDXGIAdapter = factory.EnumAdapterByLuid(luid).unwrap();
            let (mut device, mut context): (Option<ID3D11Device>, Option<ID3D11DeviceContext>) = (None, None);
            D3D11CreateDevice(
                &adapter,
                D3D_DRIVER_TYPE_UNKNOWN,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_FLAG(0),
                None,
                D3D11_SDK_VERSION,
                Some(&raw mut device),
                None,
                Some(&raw mut context),
            )
            .unwrap();
            (device.unwrap().cast().unwrap(), context.unwrap().cast().unwrap())
        }
    }

    /// The center pixel of the frame's texture, which the host's device
    /// opens and copies to a texture that the CPU maps.
    fn texture_pixel(device: &ID3D11Device5, context: &ID3D11DeviceContext4, frame: &AcquiredFrame) -> [u8; 4] {
        let (size, image) = exported_image(frame);
        let ExportedImage::DxgiSharedTexture { handle, format } = image else {
            panic!("the frame has no DXGI shared texture")
        };
        assert_eq!(
            std::os::windows::io::AsRawHandle::as_raw_handle(&frame.dxgi_shared_handle().expect("dxgi handle")) as usize
                as u64,
            handle.as_raw(),
        );
        assert_eq!(DXGI_FORMAT_B8G8R8A8_UNORM.0 as u32, format);
        // SAFETY: the frame's live NT handle, which the session keeps, and
        // D3D11 calls of the host's live device.
        unsafe {
            let texture: ID3D11Texture2D = device
                .OpenSharedResource1(HANDLE(std::ptr::with_exposed_provenance_mut(handle.as_raw() as usize)))
                .unwrap();
            let mut description = D3D11_TEXTURE2D_DESC::default();
            texture.GetDesc(&raw mut description);
            assert_eq!((size.width, size.height), (description.Width, description.Height));
            assert_eq!(DXGI_FORMAT_B8G8R8A8_UNORM, description.Format);
            let staging_description = D3D11_TEXTURE2D_DESC {
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                MiscFlags: 0,
                ..description
            };
            let mut staging: Option<ID3D11Texture2D> = None;
            device.CreateTexture2D(&raw const staging_description, None, Some(&raw mut staging)).unwrap();
            let staging = staging.unwrap();
            context.CopyResource(&staging, &texture);
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&raw mut mapped)).unwrap();
            let (x, y) = (size.width as usize / 2, size.height as usize / 2);
            let mut pixel = [0u8; 4];
            std::ptr::copy_nonoverlapping(
                mapped.pData.cast::<u8>().add(y * mapped.RowPitch as usize + x * 4),
                pixel.as_mut_ptr(),
                4,
            );
            context.Unmap(&staging, 0);
            pixel
        }
    }

    #[test]
    fn a_dxgi_ring_renders_into_d3d11_textures_that_the_host_opens() {
        for (library, luid) in dxgi_devices() {
            let backend = library.backend();
            let (device, context) = host_device(luid);
            let runtime = runtime();
            let map = red_map(&runtime);
            let session = attach(&map, ring(&[ExportKind::DxgiSharedHandle]), Some(library), SyncKinds::NONE).unwrap();
            let capabilities = session.render_capabilities().unwrap();
            assert_eq!(Some(ExportKind::DxgiSharedHandle), capabilities.export_kind, "{backend:?}");
            assert_eq!(Some(SyncKind::CpuComplete), capabilities.producer_sync_kind, "{backend:?}");
            for token in 1..=2 * DEPTH as u64 {
                let frame = render_and_acquire(&session, token);
                assert_eq!(GpuSync::of(SyncKind::CpuComplete), frame.producer_sync(), "{backend:?}");
                assert_eq!(BGRA_RED, texture_pixel(&device, &context, &frame), "{backend:?}");
                frame.release(ConsumerSync::of(GpuSync::of(SyncKind::CpuComplete))).unwrap();
            }
            detach(session);
        }
    }

    /// A D3D12 ring's frames also name their textures on the device, and
    /// keep their depth on it when the ring keeps depth.
    #[cfg(feature = "d3d12")]
    #[test]
    fn a_d3d12_dxgi_ring_names_its_textures_on_the_device() {
        let Some((library, _)) = dxgi_devices().into_iter().find(|(device, _)| device.backend() == BackendType::D3D12)
        else {
            return;
        };
        let runtime = runtime();
        let map = red_map(&runtime);
        let mut exported = ring(&[ExportKind::DxgiSharedHandle]);
        exported.keep_depth = true;
        let session = attach(&map, exported, Some(library), SyncKinds::NONE).unwrap();
        let frame = render_and_acquire(&session, 1);
        let texture = frame.texture().expect("a texture");
        let Some(FrameTextureKind::D3d12 { resource, format, state, .. }) = texture.native_kind() else {
            panic!("the frame names no D3D12 texture: {texture:?}")
        };
        assert_ne!(0, *resource);
        assert_eq!(DXGI_FORMAT_B8G8R8A8_UNORM.0 as u32, *format);
        assert_eq!(0, *state, "the texture rests in the common state");
        let depth = texture.depth.clone().expect("a depth texture");
        assert!(matches!(depth.texture, mln_runtime::NativeTexture::D3d12 { .. }), "{depth:?}");
        assert_eq!(None, depth.export);
        frame.release(ConsumerSync::of(GpuSync::of(SyncKind::CpuComplete))).unwrap();
        detach(session);
    }

    /// A D3D12 exported ring orders frames on the device's direct queue when
    /// the host asks for queue order, and defers releasing a resized
    /// generation's resources past the queue's work.
    #[cfg(feature = "d3d12")]
    #[test]
    fn a_d3d12_dxgi_ring_hands_frames_over_in_queue_order() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
            D3D12_HEAP_TYPE_READBACK, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DESC,
            D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_SUBRESOURCE_FOOTPRINT, D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
            D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12CommandAllocator, ID3D12CommandQueue, ID3D12Device, ID3D12Fence,
            ID3D12GraphicsCommandList, ID3D12Resource,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN;

        struct PendingRead {
            _allocator: ID3D12CommandAllocator,
            readback: ID3D12Resource,
            done: ID3D12Fence,
            width: u32,
            height: u32,
            row_pitch: u32,
        }
        impl PendingRead {
            fn finish(self) -> [u8; 4] {
                // SAFETY: wait for the GPU copy to complete before reading back
                // or dropping the command allocator that owns its commands.
                unsafe {
                    self.done.SetEventOnCompletion(1, HANDLE::default()).unwrap();
                    let mut data = std::ptr::null_mut();
                    self.readback.Map(0, None, Some(&raw mut data)).unwrap();
                    let offset = ((self.height / 2) * self.row_pitch + (self.width / 2) * 4) as usize;
                    let mut pixel = [0u8; 4];
                    std::ptr::copy_nonoverlapping(data.cast::<u8>().add(offset), pixel.as_mut_ptr(), 4);
                    self.readback.Unmap(0, None);
                    pixel
                }
            }
        }

        let Some((library, _)) = dxgi_devices().into_iter().find(|(device, _)| device.backend() == BackendType::D3D12)
        else {
            return;
        };
        let sync = library.export_sync_kinds();
        assert!(sync.producer.contains(SyncKind::QueueOrder));
        assert!(sync.consumer.contains(SyncKind::QueueOrder));
        let Device::D3d12(ref d3d_device) = library else { unreachable!() };
        let (d3d, queue): (ID3D12Device, ID3D12CommandQueue) =
            (d3d_device.device().clone(), d3d_device.queue().clone());

        let submit_read = |frame: &AcquiredFrame| -> PendingRead {
            let texture = frame.texture().expect("a texture");
            let Some(FrameTextureKind::D3d12 { resource, .. }) = texture.native_kind() else {
                panic!("the frame names no D3D12 texture: {texture:?}")
            };
            let (width, height) = (texture.size.width, texture.size.height);
            let row_pitch = (width * 4).next_multiple_of(256);
            // SAFETY: the frame's live ID3D12Resource and the shared direct queue.
            unsafe {
                let raw = std::ptr::with_exposed_provenance_mut::<std::ffi::c_void>(*resource as usize);
                let src_resource = ID3D12Resource::from_raw_borrowed(&raw).expect("non-null resource");
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(row_pitch * height),
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_UNKNOWN,
                    SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_NONE,
                    Alignment: 0,
                };
                let mut readback: Option<ID3D12Resource> = None;
                d3d.CreateCommittedResource(
                    &raw const heap,
                    D3D12_HEAP_FLAG_NONE,
                    &raw const desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &raw mut readback,
                )
                .unwrap();
                let readback = readback.unwrap();
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                                Width: width,
                                Height: height,
                                Depth: 1,
                                RowPitch: row_pitch,
                            },
                        },
                    },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(src_resource),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let allocator: ID3D12CommandAllocator =
                    d3d.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList =
                    d3d.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
                list.CopyTextureRegion(&raw const dst, 0, 0, 0, &raw const src, None);
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                let done: ID3D12Fence = d3d.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                queue.Signal(&done, 1).unwrap();
                PendingRead { _allocator: allocator, readback, done, width, height, row_pitch }
            }
        };

        let runtime = runtime();
        let map = red_map(&runtime);
        let queue_order = SyncKinds::of(&[SyncKind::QueueOrder]);
        let session = attach(&map, ring(&[ExportKind::DxgiSharedHandle]), Some(library), queue_order).unwrap();
        let capabilities = session.render_capabilities().unwrap();
        assert_eq!(Some(SyncKind::QueueOrder), capabilities.producer_sync_kind);
        assert!(capabilities.consumer_sync_kinds.contains(SyncKind::QueueOrder));
        for token in 1..=DEPTH as u64 + 1 {
            let frame = render_and_acquire(&session, token);
            assert_eq!(GpuSync::of(SyncKind::QueueOrder), frame.producer_sync());
            let pending = submit_read(&frame);
            frame.release(ConsumerSync::of(GpuSync::of(SyncKind::QueueOrder))).unwrap();
            assert_eq!(BGRA_RED, pending.finish());
        }
        // Hold a frame across a resize, submit a read on the shared queue, and
        // release it in queue order while the read is in flight so the retired
        // generation tears down through deferred destruction.
        let held = render_and_acquire(&session, 10);
        wait(|r| session.resize(LogicalExtent::new(Size::new(32, 24), 1.0), r));
        let pending_held = submit_read(&held);
        held.release(ConsumerSync::of(GpuSync::of(SyncKind::QueueOrder))).unwrap();
        let resized = render_and_acquire(&session, 11);
        assert_eq!(Size::new(32, 24), exported_image(&resized).0);
        let pending_resized = submit_read(&resized);
        resized.release(ConsumerSync::of(GpuSync::of(SyncKind::QueueOrder))).unwrap();
        assert_eq!(BGRA_RED, pending_held.finish());
        assert_eq!(BGRA_RED, pending_resized.finish());
        detach(session);
    }

    /// Each frame hands over with the session's D3D12 fence, which the host
    /// waits for on its D3D11 device, and comes back with the host's, which
    /// the next frame into the texture waits for.
    #[test]
    fn a_dxgi_ring_hands_frames_over_with_d3d12_fences() {
        for (library, luid) in dxgi_devices() {
            hands_frames_over_with_d3d12_fences(library, luid);
        }
    }

    fn hands_frames_over_with_d3d12_fences(library: Device, luid: [u8; 8]) {
        let sync = library.export_sync_kinds();
        if !sync.producer.contains(SyncKind::D3d12Fence) || !sync.consumer.contains(SyncKind::D3d12Fence) {
            eprintln!("skipped: the {:?} device shares no D3D12 fences", library.backend());
            return;
        }
        let (device, context) = host_device(luid);
        let runtime = runtime();
        let map = red_map(&runtime);
        let fences = SyncKinds::of(&[SyncKind::D3d12Fence]);
        let session = attach(&map, ring(&[ExportKind::DxgiSharedHandle]), Some(library), fences).unwrap();
        let capabilities = session.render_capabilities().unwrap();
        assert_eq!(Some(SyncKind::D3d12Fence), capabilities.producer_sync_kind);
        assert!(capabilities.consumer_sync_kinds.contains(SyncKind::D3d12Fence));
        // SAFETY: D3D11 calls of the host's live device, whose fence handle
        // the test closes once the session is gone.
        let (reads, reads_handle): (ID3D11Fence, HANDLE) = unsafe {
            let mut fence: Option<ID3D11Fence> = None;
            device.CreateFence(0, D3D11_FENCE_FLAG_SHARED, &raw mut fence).unwrap();
            let fence = fence.unwrap();
            let handle = fence.CreateSharedHandle(None, GENERIC_ALL.0, PCWSTR::null()).unwrap();
            (fence, handle)
        };
        let mut last_value = 0;
        for token in 1..=2 * DEPTH as u64 {
            let frame = render_and_acquire(&session, token);
            let sync = frame.producer_sync();
            assert_eq!(SyncKind::D3d12Fence, sync.kind);
            assert_ne!(0, sync.handle);
            assert_eq!(
                std::os::windows::io::AsRawHandle::as_raw_handle(&frame.producer_fence_handle().expect("fence handle"))
                    as usize as u64,
                sync.handle,
            );
            assert!(sync.value > last_value, "the session's fence counts up");
            last_value = sync.value;
            // SAFETY: the session's live fence handle, and D3D11 calls of the
            // host's live device.
            unsafe {
                let mut frames: Option<ID3D11Fence> = None;
                device
                    .OpenSharedFence(
                        HANDLE(std::ptr::with_exposed_provenance_mut(sync.handle as usize)),
                        &raw mut frames,
                    )
                    .unwrap();
                context.Wait(&frames.unwrap(), sync.value).unwrap();
            }
            assert_eq!(BGRA_RED, texture_pixel(&device, &context, &frame));
            // SAFETY: as above.
            unsafe {
                context.Signal(&reads, token).unwrap();
                context.Flush();
            }
            let done = GpuSync { kind: SyncKind::D3d12Fence, handle: reads_handle.0 as usize as u64, value: token };
            frame.release(ConsumerSync::of(done)).unwrap();
        }
        detach(session);
        // SAFETY: the test's handle, which the detached session let go of.
        unsafe { CloseHandle(reads_handle).unwrap() };
    }
}

#[cfg(has_metal)]
mod apple {
    use std::ffi::c_void;

    use super::*;

    #[link(name = "IOSurface", kind = "framework")]
    unsafe extern "C" {
        fn IOSurfaceLock(surface: *mut c_void, options: u32, seed: *mut u32) -> i32;
        fn IOSurfaceUnlock(surface: *mut c_void, options: u32, seed: *mut u32) -> i32;
        fn IOSurfaceGetBaseAddress(surface: *mut c_void) -> *const u8;
        fn IOSurfaceGetBytesPerRow(surface: *mut c_void) -> usize;
        fn IOSurfaceGetWidth(surface: *mut c_void) -> usize;
        fn IOSurfaceGetHeight(surface: *mut c_void) -> usize;
        fn IOSurfaceGetPixelFormat(surface: *mut c_void) -> u32;
    }

    const READ_ONLY: u32 = 1;

    /// A pixel of a frame's IOSurface, as BGRA, which it locks to read on the
    /// CPU.
    fn surface_pixel(frame: &AcquiredFrame, x: usize, y: usize) -> [u8; 4] {
        let (size, image) = exported_image(frame);
        let ExportedImage::IoSurface { surface } = image else { panic!("the frame has no IOSurface") };
        let surface = surface as usize as *mut c_void;
        // SAFETY: the frame's live surface, locked around the read.
        unsafe {
            assert_eq!(
                (size.width as usize, size.height as usize),
                (IOSurfaceGetWidth(surface), IOSurfaceGetHeight(surface))
            );
            // kCVPixelFormatType_32BGRA.
            assert_eq!(0x4247_5241, IOSurfaceGetPixelFormat(surface));
            assert_eq!(0, IOSurfaceLock(surface, READ_ONLY, std::ptr::null_mut()));
            let row = IOSurfaceGetBytesPerRow(surface);
            let data = IOSurfaceGetBaseAddress(surface);
            let mut pixel = [0u8; 4];
            std::ptr::copy_nonoverlapping(data.add(y * row + x * 4), pixel.as_mut_ptr(), 4);
            assert_eq!(0, IOSurfaceUnlock(surface, READ_ONLY, std::ptr::null_mut()));
            pixel
        }
    }

    #[test]
    fn an_io_surface_ring_renders_into_surfaces_that_the_host_reads() {
        let runtime = runtime();
        for (backend, session) in sessions_exporting(&runtime, ExportKind::IoSurface, SyncKinds::NONE) {
            assert_eq!(Some(ExportKind::IoSurface), session.render_capabilities().unwrap().export_kind);
            for token in 1..=DEPTH as u64 + 1 {
                let frame = render_and_acquire(&session, token);
                let center = surface_pixel(&frame, SIZE.width as usize / 2, SIZE.height as usize / 2);
                assert_eq!([0, 0, 255, 255], center, "{backend:?}");
                frame.release(ConsumerSync::of(GpuSync::of(SyncKind::CpuComplete))).unwrap();
            }
        }
    }

    #[test]
    fn a_wrapped_metal_queue_hands_exported_frames_over_in_queue_order() {
        use mln_mtl::objc2::rc::Retained;
        use mln_mtl::objc2::runtime::ProtocolObject;
        use mln_mtl::objc2_metal::{
            MTLBlitCommandEncoder as _, MTLBuffer as _, MTLCommandBuffer as _, MTLCommandEncoder as _,
            MTLCommandQueue as _, MTLCreateSystemDefaultDevice, MTLDevice as _, MTLOrigin, MTLResourceOptions, MTLSize,
            MTLTexture,
        };

        struct PendingRead {
            buffer: Retained<ProtocolObject<dyn mln_mtl::objc2_metal::MTLBuffer>>,
            command: Retained<ProtocolObject<dyn mln_mtl::objc2_metal::MTLCommandBuffer>>,
            width: usize,
            height: usize,
            bytes_per_row: usize,
        }
        impl PendingRead {
            fn finish(self) -> [u8; 4] {
                self.command.waitUntilCompleted();
                let offset = (self.height / 2) * self.bytes_per_row + (self.width / 2) * 4;
                let mut pixel = [0u8; 4];
                // SAFETY: shared buffer is readable once waitUntilCompleted returns.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.buffer.contents().as_ptr().cast::<u8>().add(offset),
                        pixel.as_mut_ptr(),
                        4,
                    );
                }
                pixel
            }
        }

        if !crate::support::backend_selected(BackendType::Metal) {
            return;
        }
        let Some(mtl_device) = MTLCreateSystemDefaultDevice() else {
            eprintln!("skipped: no Metal device");
            return;
        };
        let Some(mtl_queue) = mtl_device.newCommandQueue() else {
            eprintln!("skipped: Metal device made no command queue");
            return;
        };

        // A library device owns its own command queue, so it offers no queue
        // order for exported rings.
        let library = Device::Metal(mln_mtl::Device::new(None).unwrap());
        let library_sync = library.export_sync_kinds();
        assert!(!library_sync.producer.contains(SyncKind::QueueOrder));
        assert!(!library_sync.consumer.contains(SyncKind::QueueOrder));

        let runtime = runtime();
        let map = red_map(&runtime);
        let queue_order = SyncKinds::of(&[SyncKind::QueueOrder]);
        let error = attach(&map, ring(&[ExportKind::IoSurface]), Some(library), queue_order).unwrap_err();
        assert_eq!(ErrorKind::Unsupported, error.kind);

        // Wrapping the host's command queue lets an exported ring synchronize
        // by queue order alone.
        // SAFETY: live Metal device and command queue on it.
        let wrapped = Device::Metal(
            unsafe {
                mln_mtl::Device::from_raw(
                    Retained::as_ptr(&mtl_device) as *mut c_void,
                    Retained::as_ptr(&mtl_queue) as *mut c_void,
                )
            }
            .unwrap(),
        );
        let sync = wrapped.export_sync_kinds();
        assert!(sync.producer.contains(SyncKind::QueueOrder));
        assert!(sync.consumer.contains(SyncKind::QueueOrder));

        let submit_read = |frame: &AcquiredFrame| {
            let texture = frame.texture().expect("a texture");
            let Some(FrameTextureKind::Metal { texture: ptr, .. }) = texture.native_kind() else {
                panic!("the frame names no Metal texture: {texture:?}")
            };
            let (width, height) = (texture.size.width as usize, texture.size.height as usize);
            let bytes_per_row = width * 4;
            let buffer = mtl_device
                .newBufferWithLength_options(bytes_per_row * height, MTLResourceOptions::StorageModeShared)
                .expect("readback buffer");
            let command = mtl_queue.commandBuffer().expect("command buffer");
            let blit = command.blitCommandEncoder().expect("blit encoder");
            // SAFETY: the frame's live MTLTexture on the same device and queue.
            let mtl_texture =
                unsafe { &*(std::ptr::with_exposed_provenance::<ProtocolObject<dyn MTLTexture>>(*ptr as usize)) };
            // SAFETY: coordinates and buffer length match the texture's size.
            unsafe {
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                    mtl_texture,
                    0,
                    0,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                    MTLSize { width, height, depth: 1 },
                    &buffer,
                    0,
                    bytes_per_row,
                    bytes_per_row * height,
                );
            }
            blit.endEncoding();
            command.commit();
            PendingRead { buffer, command, width, height, bytes_per_row }
        };

        let session = attach(&map, ring(&[ExportKind::IoSurface]), Some(wrapped), queue_order).unwrap();
        let capabilities = session.render_capabilities().unwrap();
        assert_eq!(Some(SyncKind::QueueOrder), capabilities.producer_sync_kind);
        assert!(capabilities.consumer_sync_kinds.contains(SyncKind::QueueOrder));
        for token in 1..=DEPTH as u64 + 1 {
            let frame = render_and_acquire(&session, token);
            assert_eq!(GpuSync::of(SyncKind::QueueOrder), frame.producer_sync());
            let pending = submit_read(&frame);
            frame.release(ConsumerSync::of(GpuSync::of(SyncKind::QueueOrder))).unwrap();
            assert_eq!([0, 0, 255, 255], pending.finish());
        }
        // Hold a frame across a resize, submit a read on the shared queue, and
        // release it in queue order while the read is still in flight.
        let held = render_and_acquire(&session, 10);
        wait(|r| session.resize(LogicalExtent::new(Size::new(32, 24), 1.0), r));
        let pending_held = submit_read(&held);
        held.release(ConsumerSync::of(GpuSync::of(SyncKind::QueueOrder))).unwrap();
        let resized = render_and_acquire(&session, 11);
        assert_eq!(Size::new(32, 24), exported_image(&resized).0);
        let pending_resized = submit_read(&resized);
        resized.release(ConsumerSync::of(GpuSync::of(SyncKind::QueueOrder))).unwrap();
        assert_eq!([0, 0, 255, 255], pending_held.finish());
        assert_eq!([0, 0, 255, 255], pending_resized.finish());
        detach(session);
    }
}

#[cfg(target_os = "android")]
mod android {
    use std::ffi::{c_int, c_void};

    use super::*;

    #[repr(C)]
    #[derive(Default)]
    struct Desc {
        width: u32,
        height: u32,
        layers: u32,
        format: u32,
        usage: u64,
        stride: u32,
        rfu0: u32,
        rfu1: u64,
    }

    #[link(name = "nativewindow")]
    unsafe extern "C" {
        fn AHardwareBuffer_describe(buffer: *const c_void, desc: *mut Desc);
        fn AHardwareBuffer_lock(
            buffer: *mut c_void,
            usage: u64,
            fence: c_int,
            rect: *const c_void,
            address: *mut *mut c_void,
        ) -> c_int;
        fn AHardwareBuffer_unlock(buffer: *mut c_void, fence: *mut c_int) -> c_int;
    }

    const RED: [u8; 4] = [255, 0, 0, 255];
    const FORMAT_R8G8B8A8_UNORM: u32 = 1;
    const USAGE_CPU_READ_OFTEN: u64 = 3;
    const USAGE_GPU_SAMPLED_IMAGE: u64 = 1 << 8;
    const USAGE_GPU_COLOR_OUTPUT: u64 = 1 << 9;

    /// The backends whose devices export hardware buffers on Android.
    const EXPORTING: [BackendType; 2] = [BackendType::Vulkan, BackendType::OpenGL];

    /// A session of a map of `style` on a device of `backend`, whose ring of
    /// hardware buffers the CPU reads, or `None` where the device exports
    /// none.
    fn session(runtime: &Runtime, backend: BackendType, style: &str, producer: SyncKinds) -> Option<Session> {
        let device = device_of(backend)?;
        if !device.export_kinds().contains(ExportKind::AndroidHardwareBuffer) {
            eprintln!("skipped: the {backend:?} device exports no hardware buffers");
            return None;
        }
        let options = mln_runtime::MapOptions {
            map: mln_engine::map::MapOptions { size: SIZE, map_mode: MapMode::Continuous, ..Default::default() },
            ..Default::default()
        };
        let map = crate::support::map_with(runtime, options);
        wait(|r| map.set_style_json(style.to_owned(), r));
        let ring = ExportedRing {
            android_hardware_buffer_usage: USAGE_CPU_READ_OFTEN,
            ..ring(&[ExportKind::AndroidHardwareBuffer])
        };
        Some(attach(&map, ring, Some(device), producer).unwrap())
    }

    /// Waits for a frame's producer sync file, if it has one.
    fn wait_for_producer(frame: &AcquiredFrame) {
        let sync = frame.producer_sync();
        if sync.kind != SyncKind::SyncFd || (sync.handle as i64) < 0 {
            return;
        }
        let mut waiting = libc::pollfd { fd: sync.handle as i32, events: libc::POLLIN, revents: 0 };
        // SAFETY: a poll of the frame's live sync file.
        assert_eq!(1, unsafe { libc::poll(&raw mut waiting, 1, 10_000) }, "the frame's sync file signals");
    }

    /// The pixel at `x`, `y` from the first row of a frame's hardware
    /// buffer, which the CPU locks to read once the frame is done.
    fn pixel(frame: &AcquiredFrame, x: u32, y: u32) -> [u8; 4] {
        wait_for_producer(frame);
        let (size, image) = exported_image(frame);
        let ExportedImage::AndroidHardwareBuffer { buffer } = image else { panic!("the frame has no hardware buffer") };
        let buffer = buffer as usize as *mut c_void;
        let mut desc = Desc::default();
        // SAFETY: the frame's live buffer, locked around the read.
        unsafe {
            AHardwareBuffer_describe(buffer, &raw mut desc);
            assert_eq!((size.width, size.height, 1), (desc.width, desc.height, desc.layers));
            assert_eq!(FORMAT_R8G8B8A8_UNORM, desc.format);
            let usage = USAGE_GPU_COLOR_OUTPUT | USAGE_GPU_SAMPLED_IMAGE | USAGE_CPU_READ_OFTEN;
            assert_eq!(usage, desc.usage & usage);
            let mut data = std::ptr::null_mut();
            assert_eq!(0, AHardwareBuffer_lock(buffer, USAGE_CPU_READ_OFTEN, -1, std::ptr::null(), &raw mut data));
            let offset = (y as usize * desc.stride as usize + x as usize) * 4;
            let mut pixel = [0u8; 4];
            std::ptr::copy_nonoverlapping(data.cast::<u8>().add(offset), pixel.as_mut_ptr(), 4);
            assert_eq!(0, AHardwareBuffer_unlock(buffer, std::ptr::null_mut()));
            pixel
        }
    }

    /// What the host's reads of `frame` end with: a sync file where the
    /// session waits for one, here a duplicate of the frame's own, which
    /// has signaled, and a finished read otherwise.
    fn consumer_of(frame: &AcquiredFrame, consumers: SyncKinds) -> ConsumerSync {
        use std::os::fd::AsRawFd as _;
        let sync = frame.producer_sync();
        if !consumers.contains(SyncKind::SyncFd) || sync.kind != SyncKind::SyncFd || (sync.handle as i64) < 0 {
            return ConsumerSync::of(GpuSync::of(SyncKind::CpuComplete));
        }
        let sync_fd = frame.producer_sync_fd().expect("producer sync fd");
        assert_eq!(sync_fd.as_raw_fd() as u64, sync.handle);
        let file = sync_fd.try_clone_to_owned().unwrap();
        let handle = file.as_raw_fd() as u64;
        ConsumerSync { sync: GpuSync { kind: SyncKind::SyncFd, handle, value: 0 }, sync_file: Some(file) }
    }

    #[test]
    fn a_hardware_buffer_ring_renders_into_buffers_that_the_cpu_reads() {
        for backend in EXPORTING {
            let runtime = runtime();
            let producer = SyncKinds::of(&[SyncKind::SyncFd, SyncKind::CpuComplete]);
            let Some(session) = session(&runtime, backend, &crate::support::solid_style("#ff0000"), producer) else {
                continue;
            };
            let capabilities = session.render_capabilities().unwrap();
            assert_eq!(Some(ExportKind::AndroidHardwareBuffer), capabilities.export_kind, "{backend:?}");
            eprintln!(
                "{backend:?}: producer {:?}, consumers {:?}",
                capabilities.producer_sync_kind,
                capabilities.consumer_sync_kinds.iter().collect::<Vec<_>>()
            );
            for token in 1..=2 * DEPTH as u64 {
                let frame = render_and_acquire(&session, token);
                assert_eq!(capabilities.producer_sync_kind, Some(frame.producer_sync().kind), "{backend:?}");
                assert_eq!(RED, pixel(&frame, SIZE.width / 2, SIZE.height / 2), "{backend:?}");
                let consumer = consumer_of(&frame, capabilities.consumer_sync_kinds);
                frame.release(consumer).unwrap();
            }
            detach(session);
        }
    }

    /// A hardware buffer's readers, such as a texture or a `SurfaceFlinger`
    /// layer, take its first row as the top of the image: the map's north.
    #[test]
    fn a_hardware_buffer_starts_at_the_top_of_the_map() {
        let north = r##"{"version":8,"transition":{"duration":0,"delay":0},"sources":{"north":{"type":"geojson","data":{"type":"Polygon","coordinates":[[[-180,0],[180,0],[180,85],[-180,85],[-180,0]]]}}},"layers":[{"id":"bg","type":"background","paint":{"background-color":"#ff0000"}},{"id":"north","type":"fill","source":"north","paint":{"fill-color":"#0000ff","fill-antialias":false}}]}"##;
        for backend in EXPORTING {
            let runtime = runtime();
            let Some(session) = session(&runtime, backend, north, SyncKinds::NONE) else { continue };
            // The fill loads after the first frame.
            let frame = render_loaded_and_acquire(&session);
            assert_eq!([0, 0, 255, 255], pixel(&frame, SIZE.width / 2, SIZE.height / 4), "{backend:?}");
            assert_eq!(RED, pixel(&frame, SIZE.width / 2, SIZE.height * 3 / 4), "{backend:?}");
            drop(frame);
            detach(session);
        }
    }
}
