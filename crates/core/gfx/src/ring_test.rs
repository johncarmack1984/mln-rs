#![expect(clippy::disallowed_types, reason = "single-threaded test harness")]

use std::any::Any;
use std::cell::RefCell;

use super::*;
use crate::export::ExportedImage;
use crate::gpu::{
    BindingsDesc, BindingsId, BufferDesc, BufferId, Caps, ClipDepthRange, Draw, FramebufferOrigin, GeometryDesc,
    GeometryId, PassDesc, PipelineDesc, PipelineId, ReadbackId, SamplerId, ShaderId, ShaderKey, SlotMap,
    StencilClearMethod, TextureFormat, TextureRegion,
};
use crate::texture2d::SamplerState;
use crate::util_hash::HashMap;

/// A `Gpu` of textures alone, which records what its submits wait for.
#[derive(Default)]
struct FakeGpu {
    /// Each texture, and the host's image it imports, if any.
    textures: SlotMap<TextureId, Option<u32>>,
    texture_waits: HashMap<TextureId, Vec<u32>>,
    next_waits: Vec<u32>,
    /// What each flush waited for.
    submits: Vec<Vec<u32>>,
    /// Whether each flush waited on the CPU.
    flush_waits: Vec<bool>,
    signals: u64,
    /// The waits that the ring let go of after a submit.
    waited: Vec<u32>,
    /// The handed objects released with the `Gpu`.
    released_handed: Vec<u64>,
    /// The slots and consumer waits prepared before submission (`None` for release/replace).
    prepared: Vec<(Option<usize>, Option<u32>)>,
    /// Whether `prepare_submit` fails for frames.
    reject_prepare: bool,
    /// Whether flushes fail, as on a lost device.
    lost: bool,
}

impl FakeGpu {
    fn imported(&self) -> Vec<u32> {
        let mut images: Vec<u32> = self.textures.values().filter_map(|image| *image).collect();
        images.sort_unstable();
        images
    }
}

fn unsupported<T>() -> Result<T, GpuError> {
    Err(GpuError::Unsupported("a fake".to_owned()))
}

impl Gpu for FakeGpu {
    fn caps(&self) -> &Caps {
        const CAPS: Caps = Caps {
            buffer_offset_alignment: 4,
            max_texture_size: 4096,
            half_float_render_targets: false,
            clip_depth: ClipDepthRange::ZeroToOne,
            framebuffer_origin: FramebufferOrigin::TopLeft,
            stencil_clear: StencilClearMethod::Draw,
            cpu_rasterizer: false,
            max_line_width: 1.0,
            binds_vertex_buffers: false,
            shader_tile_clip: false,
        };
        &CAPS
    }
    fn create_buffer(&mut self, _: &BufferDesc<'_>) -> Result<BufferId, GpuError> {
        unsupported()
    }
    fn write_buffer(&mut self, _: BufferId, _: u64, _: &[u8]) -> Result<(), GpuError> {
        unsupported()
    }
    fn create_texture(&mut self, desc: &TextureDesc<'_>) -> Result<TextureId, GpuError> {
        if desc.size.width == 0 {
            return Err(GpuError::Invalid("an empty texture".to_owned()));
        }
        Ok(self.textures.insert(None))
    }
    fn write_texture(&mut self, _: TextureId, _: TextureRegion, _: &[u8]) -> Result<(), GpuError> {
        unsupported()
    }
    fn generate_mipmaps(&mut self, _: TextureId) -> Result<(), GpuError> {
        unsupported()
    }
    fn create_sampler(&mut self, _: SamplerState) -> Result<SamplerId, GpuError> {
        unsupported()
    }
    fn create_shader(&mut self, _: &ShaderKey) -> Result<ShaderId, GpuError> {
        unsupported()
    }
    fn create_pipeline(&mut self, _: &PipelineDesc<'_>) -> Result<PipelineId, GpuError> {
        unsupported()
    }
    fn create_bindings(&mut self, _: &BindingsDesc<'_>) -> Result<BindingsId, GpuError> {
        unsupported()
    }
    fn create_geometry(&mut self, _: &GeometryDesc<'_>) -> Result<GeometryId, GpuError> {
        unsupported()
    }
    fn destroy(&mut self, resource: ResourceId) -> Result<(), GpuError> {
        if let ResourceId::Texture(texture) = resource {
            self.textures.remove(texture);
            self.texture_waits.remove(&texture);
        }
        Ok(())
    }
    fn begin_pass(&mut self, _: &PassDesc<'_>) -> Result<(), GpuError> {
        unsupported()
    }
    fn draw(&mut self, _: &Draw) -> Result<(), GpuError> {
        unsupported()
    }
    fn lend(&mut self, _: &mut dyn FnMut(&mut dyn Any)) -> Result<(), GpuError> {
        unsupported()
    }
    fn end_pass(&mut self) -> Result<(), GpuError> {
        unsupported()
    }
    fn flush(&mut self, wait: bool) -> Result<(), GpuError> {
        if self.lost {
            return Err(GpuError::Invalid("lost".to_owned()));
        }
        self.submits.push(std::mem::take(&mut self.next_waits));
        self.flush_waits.push(wait);
        Ok(())
    }
    fn read_texture(&mut self, _: TextureId, _: TextureRegion) -> Result<ReadbackId, GpuError> {
        unsupported()
    }
    fn take_readback(&mut self, _: ReadbackId, _: bool) -> Result<Option<Vec<u8>>, GpuError> {
        unsupported()
    }
}

#[derive(Default)]
struct FakeBackend {
    gpu: FakeGpu,
    /// The name of the next image that an exporter allocates.
    next_image: u32,
}

impl RendererBackend for FakeBackend {
    type Gpu = FakeGpu;
    type Scope<'a> = &'a mut FakeGpu;

    fn gpu(&mut self) -> &mut FakeGpu {
        &mut self.gpu
    }
}

/// The host's images, by name, and whether it gave depth textures,
/// which are named one past each image's name.
#[derive(Clone)]
struct Images {
    names: Vec<u32>,
    size: Size,
    depth: bool,
}

fn images(names: &[u32]) -> Images {
    Images { names: names.to_vec(), size: Size::new(4, 4), depth: false }
}

impl RingTextures for Images {
    type Image = u32;

    fn images(&self) -> &[u32] {
        &self.names
    }
    fn same_image(a: &u32, b: &u32) -> bool {
        a == b
    }
    fn size(&self) -> Size {
        self.size
    }
    fn has_depth(&self) -> bool {
        self.depth
    }
}

/// What the test's rings did apart from their `Gpu`.
#[derive(Default)]
struct Record {
    /// How many times they waited for the frames drawn so far.
    frames_waited: usize,
    /// How many times a tear-down deferred the release of their objects.
    torn_down: usize,
    /// The waits that they let go of without a submit.
    forgotten: Vec<u32>,
}

thread_local! {
    static RECORD: RefCell<Record> = RefCell::default();
}

fn frames_waited() -> usize {
    RECORD.with_borrow(|record| record.frames_waited)
}

fn torn_down() -> usize {
    RECORD.with_borrow(|record| record.torn_down)
}

fn forgotten() -> Vec<u32> {
    RECORD.with_borrow(|record| record.forgotten.clone())
}

/// A ring whose waits are reads by number, and whose frames signal a
/// counter.
struct FakeRing {
    value: u64,
}

impl RingBackend for FakeRing {
    type Gpu = FakeGpu;
    type Renderer = FakeBackend;
    type Textures = Images;
    type Wait = u32;
    /// The value of the frame's signal.
    type Handed = u64;

    fn new(_: &mut FakeBackend, images: &Images, producer: SyncKind) -> Result<Self, Error> {
        if images.names.is_empty() {
            return Err(Error::invalid_argument("no images"));
        }
        if producer == SyncKind::SyncFd {
            return Err(Error::unsupported("no sync files"));
        }
        Ok(FakeRing { value: 0 })
    }
    fn check_replacement(&self, current: &Images, next: &Images) -> Result<(), Error> {
        if current.depth == next.depth { Ok(()) } else { Err(Error::unsupported("a ring keeps its depth")) }
    }
    fn targets(_: &FakeGpu, _: &Images) -> Result<TargetFormats, Error> {
        Ok(TargetFormats {
            color: Some(TextureFormat::Rgba8Unorm),
            depth_stencil: Some(TextureFormat::Depth24PlusStencil8),
        })
    }
    fn import(gpu: &mut FakeGpu, images: &Images, slot: usize, depth: bool) -> Result<TextureId, GpuError> {
        let name = images.names.get(slot).ok_or(GpuError::UnknownId("slot"))? + u32::from(depth);
        Ok(gpu.textures.insert(Some(name)))
    }
    fn wait_for(&mut self, _: &mut FakeGpu, consumer: ConsumerSync) -> Result<Option<u32>, Error> {
        match consumer.sync.kind {
            SyncKind::QueueOrder => Ok(None),
            SyncKind::VulkanTimelineSemaphore => Ok(Some(consumer.sync.value as u32)),
            kind => Err(Error::unsupported(format!("no {kind:?}"))),
        }
    }
    fn wait_before_using(gpu: &mut FakeGpu, texture: TextureId, wait: &u32) -> Result<(), GpuError> {
        gpu.texture_waits.entry(texture).or_default().push(*wait);
        Ok(())
    }
    fn take_waits_into_next_submit(gpu: &mut FakeGpu, texture: TextureId) {
        gpu.next_waits.extend(gpu.texture_waits.remove(&texture).unwrap_or_default());
    }
    fn forget_waits(gpu: &mut FakeGpu, texture: TextureId) -> bool {
        gpu.texture_waits.remove(&texture).is_some()
    }
    fn waited(gpu: &mut FakeGpu, wait: u32) {
        gpu.waited.push(wait);
    }
    fn prepare_submit(
        &mut self,
        gpu: &mut FakeGpu,
        _textures: &Images,
        slot: Option<usize>,
        wait: Option<&u32>,
    ) -> bool {
        gpu.prepared.push((slot, wait.copied()));
        !(gpu.reject_prepare && slot.is_some())
    }
    fn signal_after_next_submit(&mut self, gpu: &mut FakeGpu) {
        self.value += 1;
        gpu.signals = self.value;
    }
    fn producer_sync(&mut self, _: &mut FakeGpu) -> Option<(GpuSync, Option<u64>)> {
        let sync = GpuSync { kind: SyncKind::VulkanTimelineSemaphore, handle: 1, value: self.value };
        Some((sync, Some(self.value)))
    }
    fn release_handed(gpu: &mut FakeGpu, handed: u64) {
        gpu.released_handed.push(handed);
    }
    fn tear_down(&mut self, _: &mut FakeGpu) {
        RECORD.with_borrow_mut(|record| record.torn_down += 1);
    }
    fn wait_for_frames(&self, _: &str) {
        RECORD.with_borrow_mut(|record| record.frames_waited += 1);
    }
    fn forget(wait: u32) {
        RECORD.with_borrow_mut(|record| record.forgotten.push(wait));
    }
}

fn timeline(value: u64) -> ConsumerSync {
    ConsumerSync::of(GpuSync { kind: SyncKind::VulkanTimelineSemaphore, handle: 1, value })
}

fn target(backend: &mut FakeBackend, names: &[u32]) -> BorrowedTarget<FakeRing> {
    BorrowedTarget::new(backend, images(names), SyncKind::VulkanTimelineSemaphore).expect("a ring")
}

#[test]
fn a_frame_waits_for_the_hosts_reads_of_its_slot_once() {
    let mut backend = FakeBackend::default();
    let mut ring = target(&mut backend, &[10, 20]);
    let gpu = &mut backend.gpu;
    assert_eq!(gpu.imported(), [10, 20]);
    ring.release(gpu, 1, timeline(7)).expect("a release");
    ring.select(1);
    let image = ring.begin_frame(gpu).expect("a frame");
    // A frame begun again attaches its wait once.
    assert_eq!(ring.begin_frame(gpu), Some(image));
    assert_eq!(gpu.texture_waits[&image.color], [7]);
    assert!(image.depth_stencil.is_some_and(|depth| gpu.textures.get(depth) == Some(&None)));
    assert_eq!(
        ring.end_frame(gpu),
        Ok(Handoff::GivenBack {
            slot: 1,
            sync: GpuSync { kind: SyncKind::VulkanTimelineSemaphore, handle: 1, value: 1 }
        })
    );
    assert_eq!(gpu.submits, [vec![7]]);
    assert_eq!(gpu.signals, 1);
    // The submit took the wait: the next frame waits for nothing.
    ring.begin_frame(gpu);
    ring.end_frame(gpu).expect("the frame");
    assert_eq!(gpu.submits.last(), Some(&vec![]));
    // A slot that the host gave up waits for nothing, and a slot the ring
    // lacks fails.
    ring.release(gpu, 0, timeline(8)).expect("a release");
    ring.discard(gpu, 0);
    assert!(ring.release(gpu, 2, timeline(9)).is_err());
    ring.tear_down(gpu);
    assert!(gpu.textures.is_empty());
    // A torn-down ring has no slots.
    assert!(ring.release(gpu, 0, timeline(9)).is_err());
}

#[test]
fn a_ring_lets_go_of_each_wait_once() {
    let mut backend = FakeBackend::default();
    let mut ring = target(&mut backend, &[10, 20]);
    let gpu = &mut backend.gpu;
    // The submit that takes a frame's wait has it go after its work.
    ring.release(gpu, 0, timeline(7)).expect("a release");
    ring.begin_frame(gpu);
    ring.end_frame(gpu).expect("the frame");
    assert_eq!(gpu.waited, [7]);
    // A release replaces the slot's wait, and one that fails leaves the
    // slot waiting for nothing.
    ring.release(gpu, 1, timeline(8)).expect("a release");
    ring.release(gpu, 1, timeline(9)).expect("a release");
    let fence = ConsumerSync::of(GpuSync { kind: SyncKind::D3d12Fence, handle: 1, value: 10 });
    assert!(ring.release(gpu, 1, fence).is_err());
    assert_eq!(forgotten(), [8, 9]);
    ring.select(1);
    let image = ring.begin_frame(gpu).expect("a frame");
    assert!(!gpu.texture_waits.contains_key(&image.color));
    ring.end_frame(gpu).expect("the frame");
    assert_eq!(gpu.submits.last(), Some(&vec![]));
    // A tear-down lets go of the waits that no frame took at once.
    ring.release(gpu, 0, timeline(100)).expect("a release");
    ring.release(gpu, 1, timeline(11)).expect("a release");
    ring.tear_down(gpu);
    assert_eq!(forgotten(), [8, 9, 100, 11]);
    assert_eq!(gpu.waited, [7]);
}

fn sync(value: u64) -> GpuSync {
    GpuSync { kind: SyncKind::VulkanTimelineSemaphore, handle: 1, value }
}

// The host's reads don't hold up a release: its sync comes after the
// ring's own work, which waits for them on the GPU.
#[test]
fn a_release_hands_over_the_sync_after_its_work_on_the_textures() {
    let mut backend = FakeBackend::default();
    let mut ring = target(&mut backend, &[10, 20]);
    let gpu = &mut backend.gpu;
    ring.release(gpu, 0, timeline(7)).expect("a release");
    ring.release(gpu, 1, timeline(8)).expect("a release");
    let image = ring.begin_frame(gpu).expect("a frame");
    // A pass of the frame took the wait into the work recorded so far.
    FakeRing::take_waits_into_next_submit(gpu, image.color);
    assert_eq!(ring.release_textures(gpu).expect("a release of the textures"), sync(1));
    assert_eq!((gpu.submits.clone(), gpu.signals), (vec![vec![7]], 1));
    assert_eq!((gpu.waited.clone(), forgotten()), (vec![7], vec![8]));
    // It keeps what the sync handed over, and draws no frame.
    assert_eq!(ring.handed, Some(1));
    assert!(gpu.textures.is_empty());
    assert_eq!(ring.begin_frame(gpu), None);
    assert_eq!(ring.end_frame(gpu), Ok(Handoff::Dropped));
    assert!(ring.release_textures(gpu).is_err());
    assert!(ring.replace(gpu, images(&[10, 20])).is_err());
    ring.tear_down(gpu);
    assert_eq!((frames_waited(), torn_down()), (0, 1));
}

// A submit that fails, as on a lost device, gives no sync to wait for:
// the release, replacement, or frame handoff fails, and the ring keeps its
// textures.
#[test]
fn a_release_or_replacement_whose_submit_fails_keeps_the_textures() {
    let mut backend = FakeBackend::default();
    let mut ring = target(&mut backend, &[10, 20]);
    let gpu = &mut backend.gpu;
    gpu.lost = true;
    ring.begin_frame(gpu);
    assert!(ring.end_frame(gpu).is_err());
    assert!(ring.replace(gpu, images(&[20, 30])).is_err());
    assert!(ring.release_textures(gpu).is_err());
    assert_eq!(gpu.imported(), [10, 20]);
    gpu.lost = false;
    assert_eq!(ring.replace(gpu, images(&[20, 30])).expect("a replacement").kind, SyncKind::VulkanTimelineSemaphore);
    assert_eq!(gpu.imported(), [20, 30]);
}

// A tear-down or a replacement never blocks: the ring's objects go once
// the frames are done. Only a target dropped without its tear-down, and
// so without a `Gpu` to defer to, waits for its frames.
#[test]
fn a_ring_waits_for_its_frames_only_when_dropped_without_a_tear_down() {
    let mut backend = FakeBackend::default();
    let mut ring = target(&mut backend, &[10, 20]);
    ring.release(&mut backend.gpu, 0, timeline(7)).expect("a release");
    ring.replace(&mut backend.gpu, images(&[20, 30])).expect("a replacement");
    ring.tear_down(&mut backend.gpu);
    assert_eq!((frames_waited(), torn_down()), (0, 1));
    assert_eq!(forgotten(), [7]);
    drop(ring);
    assert_eq!(frames_waited(), 0);
    // Dropped without a tear-down, it waits as it drops.
    let mut ring = target(&mut backend, &[10]);
    ring.release(&mut backend.gpu, 0, timeline(8)).expect("a release");
    drop(ring);
    assert_eq!((frames_waited(), torn_down()), (1, 1));
    assert_eq!(forgotten(), [7, 8]);
}

#[test]
fn a_frame_left_unended_lets_go_of_a_wait_that_no_pass_took_at_once() {
    let mut backend = FakeBackend::default();
    let mut ring = target(&mut backend, &[10]);
    let gpu = &mut backend.gpu;
    ring.release(gpu, 0, timeline(7)).expect("a release");
    ring.begin_frame(gpu);
    // A tear-down submits the frame, which drew nothing and so waits for
    // no host, and lets go of the wait at once.
    ring.tear_down(gpu);
    assert_eq!(gpu.submits, [Vec::<u32>::new()]);
    assert_eq!((forgotten(), gpu.waited.clone()), (vec![7], vec![]));
    drop(ring);
    // Without a gpu, a drop leaves the wait to the backend.
    let mut ring = target(&mut backend, &[10]);
    ring.release(&mut backend.gpu, 0, timeline(8)).expect("a release");
    ring.begin_frame(&mut backend.gpu);
    drop(ring);
    assert_eq!(forgotten(), [7]);
}

#[test]
fn a_replaced_ring_keeps_the_waits_of_the_images_it_has_again() {
    let mut backend = FakeBackend::default();
    let mut ring = target(&mut backend, &[10, 20]);
    let gpu = &mut backend.gpu;
    ring.release(gpu, 0, timeline(7)).expect("a release");
    ring.release(gpu, 1, timeline(8)).expect("a release");
    // Of another depth, or with depth textures, the ring keeps its own.
    assert!(ring.replace(gpu, images(&[30])).is_err());
    assert!(ring.replace(gpu, Images { depth: true, ..images(&[20, 30]) }).is_err());
    assert_eq!(ring.replace(gpu, images(&[20, 30])).expect("a replacement"), sync(1));
    assert_eq!(gpu.imported(), [20, 30]);
    // The ring lets go of image 10's read at once.
    assert_eq!(forgotten(), [7]);
    // Image 20 keeps its read, at slot 0.
    let image = ring.begin_frame(gpu).expect("a frame");
    assert_eq!(gpu.texture_waits[&image.color], [8]);
    ring.end_frame(gpu).expect("the frame");
    assert_eq!(gpu.submits.last(), Some(&vec![8]));
}

#[test]
fn a_ring_that_lets_go_of_a_begun_frame_submits_only_the_waits_that_it_drew_with() {
    let mut backend = FakeBackend::default();
    let mut ring = target(&mut backend, &[10, 20]);
    let gpu = &mut backend.gpu;
    ring.release(gpu, 0, timeline(7)).expect("a release");
    let image = ring.begin_frame(gpu).expect("a frame");
    // A pass of the frame took the wait into the work recorded so far.
    FakeRing::take_waits_into_next_submit(gpu, image.color);
    ring.replace(gpu, images(&[20, 30])).expect("a replacement");
    assert_eq!(gpu.submits, [vec![7]]);
    assert_eq!(gpu.waited, [7]);
    // A frame begun on a texture that the new ring has again, which
    // drew nothing, leaves the wait to the texture's next frame: the
    // replacement's submit waits for no host.
    ring.release(gpu, 0, timeline(8)).expect("a release");
    ring.begin_frame(gpu);
    ring.replace(gpu, images(&[20, 40])).expect("a replacement");
    assert_eq!(gpu.submits, [vec![7], vec![]]);
    let image = ring.begin_frame(gpu).expect("a frame");
    assert_eq!(gpu.texture_waits[&image.color], [8]);
    ring.end_frame(gpu).expect("the frame");
    assert_eq!(gpu.submits.last(), Some(&vec![8]));
    assert_eq!(gpu.waited, [7, 8]);
    // A frame that drew nothing waits for no host as the ring goes, and
    // lets go of its wait at once.
    ring.release(gpu, 1, timeline(9)).expect("a release");
    ring.select(1);
    ring.begin_frame(gpu);
    ring.tear_down(gpu);
    assert_eq!(gpu.submits.last(), Some(&vec![]));
    assert_eq!(gpu.waited, [7, 8]);
    assert!(gpu.texture_waits.is_empty());
    assert_eq!(forgotten(), [9]);
}

#[test]
fn a_ring_imports_the_hosts_depth_or_makes_its_own() {
    let mut backend = FakeBackend::default();
    let ring = BorrowedTarget::<FakeRing>::new(
        &mut backend,
        Images { depth: true, ..images(&[10, 20]) },
        SyncKind::QueueOrder,
    )
    .expect("a ring");
    assert_eq!(backend.gpu.imported(), [10, 11, 20, 21]);
    drop(ring);
    // An own depth texture that fails leaves nothing imported.
    let empty = Images { size: Size::new(0, 4), ..images(&[10]) };
    assert!(Imports::new::<FakeRing>(&mut backend.gpu, &empty).is_err());
    assert_eq!(backend.gpu.imported(), [10, 11, 20, 21]);
    assert!(BorrowedTarget::<FakeRing>::new(&mut backend, images(&[10]), SyncKind::SyncFd).is_err());
}

/// A frame stores the depth that the host gave the ring, which the host
/// reads after it, and discards the ring's own.
#[test]
fn a_frame_keeps_the_hosts_depth_alone() {
    let mut backend = FakeBackend::default();
    for (hosts, keeps) in [(true, true), (false, false)] {
        let images = Images { depth: hosts, ..images(&[10]) };
        let mut imports = Imports::new::<FakeRing>(&mut backend.gpu, &images).expect("the imports");
        let image = imports.frame_image(0).expect("the frame's image");
        assert_eq!(image.keeps_depth, keeps, "the host's depth: {hosts}");
        imports.tear_down(&mut backend.gpu);
    }
}

/// Images by name, of the backend's counter.
struct FakeExporter {
    depth: usize,
}

impl Exporter for FakeExporter {
    type Ring = FakeRing;
    type Images = ();

    fn new(_: &mut FakeBackend, ring: &ExportedRing, _: ExportKind, _: SyncKind) -> Result<Self, Error> {
        Ok(FakeExporter { depth: ring.depth })
    }
    fn allocate(&self, backend: &mut FakeBackend, size: Size) -> Result<((), Images), Error> {
        let names = (0..self.depth)
            .map(|_| {
                backend.next_image += 10;
                backend.next_image
            })
            .collect();
        Ok(((), Images { names, size, depth: false }))
    }
    fn frame(&self, (): &(), images: &Images, slot: usize) -> Option<ExportedFrame> {
        let fd = *images.names.get(slot)? as i32;
        Some(ExportedFrame {
            size: images.size,
            image: ExportedImage::OpaqueFd { fd, allocation_size: 0, dedicated: true, format: 0 },
            texture: None,
            depth: None,
        })
    }
}

fn fd(frame: Option<ExportedFrame>) -> Option<i32> {
    match frame?.image {
        ExportedImage::OpaqueFd { fd, .. } => Some(fd),
        _ => None,
    }
}

#[test]
fn a_held_frame_keeps_its_generation_until_it_comes_back() {
    let mut backend = FakeBackend::default();
    let ring = ExportedRing {
        depth: 2,
        kinds: crate::export::ExportKinds::NONE,
        dma_buf_formats: Vec::new(),
        android_hardware_buffer_usage: 0,
        keep_depth: false,
    };
    let size = Size::new(4, 4);
    let mut target = ExportedTarget::<FakeExporter>::new(
        &mut backend,
        &ring,
        ExportKind::OpaqueFd,
        size,
        SyncKind::VulkanTimelineSemaphore,
    )
    .expect("a ring");
    target.select(1);
    target.begin_frame(&mut backend.gpu);
    assert!(matches!(target.end_frame(&mut backend.gpu), Ok(Handoff::Queued { slot: 1, .. })));
    assert!(!target.resize(&mut backend, size, &[1]).expect("no resize"));
    assert!(target.resize(&mut backend, Size::new(8, 8), &[1]).expect("a resize"));
    assert_eq!(target.size(), Some(Size::new(8, 8)));
    // The host holds slot 1 of the first generation.
    assert_eq!((fd(target.image(0)), fd(target.image(1))), (Some(30), Some(20)));
    assert_eq!(backend.gpu.imported(), [10, 20, 30, 40]);
    target.release(&mut backend.gpu, 1, timeline(7)).expect("a release");
    assert_eq!(backend.gpu.imported(), [30, 40]);
    assert_eq!(fd(target.image(1)), Some(40));
    // A frame of an older generation that the host gives up lets go of
    // its generation too.
    target.select(0);
    target.begin_frame(&mut backend.gpu);
    assert!(matches!(target.end_frame(&mut backend.gpu), Ok(Handoff::Queued { slot: 0, .. })));
    assert!(target.resize(&mut backend, size, &[0]).expect("a resize"));
    assert_eq!(backend.gpu.imported(), [30, 40, 50, 60]);
    target.discard(&mut backend.gpu, 0);
    assert_eq!(backend.gpu.imported(), [50, 60]);
    target.tear_down(&mut backend.gpu);
    assert!(backend.gpu.textures.is_empty());
}

#[test]
fn a_ring_releases_handed_objects_and_prepares_submits() {
    let mut backend = FakeBackend::default();
    let mut ring = target(&mut backend, &[10, 20]);
    let gpu = &mut backend.gpu;
    // Two frames into slot 0 replace the first handed object.
    ring.begin_frame(gpu);
    assert!(matches!(ring.end_frame(gpu), Ok(Handoff::GivenBack { slot: 0, .. })));
    ring.begin_frame(gpu);
    assert!(matches!(ring.end_frame(gpu), Ok(Handoff::GivenBack { slot: 0, .. })));
    assert_eq!(gpu.released_handed, [1]);
    assert_eq!(gpu.prepared, [(Some(0), None), (Some(0), None)]);
    // A failing prepare_submit fails the frame before flushing.
    gpu.reject_prepare = true;
    ring.begin_frame(gpu);
    assert!(ring.end_frame(gpu).is_err());
    assert_eq!(gpu.submits.len(), 2);
    gpu.reject_prepare = false;
    // A frame in slot 1 followed by replace releases slot 0 (unkept) and slot 1 (kept).
    ring.select(1);
    ring.begin_frame(gpu);
    assert!(matches!(ring.end_frame(gpu), Ok(Handoff::GivenBack { slot: 1, .. })));
    ring.replace(gpu, images(&[20, 30])).expect("a replacement");
    assert_eq!(gpu.released_handed, [1, 2, 3]);
    assert_eq!(gpu.prepared.last(), Some(&(None, None)));
    // A release_textures replaces the previous self.handed (4) with 5, and tear_down releases 5.
    ring.release_textures(gpu).expect("release");
    assert_eq!(gpu.released_handed, [1, 2, 3, 4]);
    ring.tear_down(gpu);
    assert_eq!(gpu.released_handed, [1, 2, 3, 4, 5]);
}

#[test]
fn prepare_submit_receives_only_its_own_slots_consumer_wait() {
    let mut backend = FakeBackend::default();
    let mut ring = target(&mut backend, &[10, 20]);
    let gpu = &mut backend.gpu;
    ring.release(gpu, 0, timeline(7)).expect("release slot 0");
    ring.release(gpu, 1, timeline(9)).expect("release slot 1");

    // Ending a frame on slot 1 sees only slot 1's wait and leaves slot 0's intact.
    ring.select(1);
    ring.begin_frame(gpu);
    assert!(matches!(ring.end_frame(gpu), Ok(Handoff::GivenBack { slot: 1, .. })));
    assert_eq!(gpu.prepared, [(Some(1), Some(9))]);
    assert_eq!(gpu.waited, [9]);

    // Ending a frame on slot 0 consumes slot 0's wait once; a second frame sees none.
    ring.select(0);
    ring.begin_frame(gpu);
    assert!(matches!(ring.end_frame(gpu), Ok(Handoff::GivenBack { slot: 0, .. })));
    ring.begin_frame(gpu);
    assert!(matches!(ring.end_frame(gpu), Ok(Handoff::GivenBack { slot: 0, .. })));
    assert_eq!(gpu.prepared, [(Some(1), Some(9)), (Some(0), Some(7)), (Some(0), None)]);
    assert_eq!(gpu.waited, [9, 7]);
}

#[test]
fn a_cpu_complete_ring_flushes_once_with_wait() {
    let mut backend = FakeBackend::default();
    let mut ring = BorrowedTarget::<FakeRing>::new(&mut backend, images(&[10]), SyncKind::CpuComplete).expect("a ring");
    let gpu = &mut backend.gpu;
    ring.begin_frame(gpu);
    assert_eq!(ring.end_frame(gpu), Ok(Handoff::GivenBack { slot: 0, sync: GpuSync::of(SyncKind::CpuComplete) }));
    assert_eq!(gpu.flush_waits, [true]);
    assert_eq!(ring.release_textures(gpu).expect("release"), GpuSync::of(SyncKind::CpuComplete));
    assert_eq!(gpu.flush_waits, [true, true]);
    ring.tear_down(gpu);
}
