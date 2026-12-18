//! How a frame is drawn into a target: the target begins the frame, the
//! renderer encodes the frame's passes into the textures the target gives it,
//! and the target ends the frame, submitting the work and handing the image
//! off. Each step takes the backend's `Gpu`, which the caller lends to all
//! three.

use crate::error::Error;
use crate::gpu::{Gpu, TargetFormats, TextureId};
use crate::size::Size;

/// The textures of the backend's `Gpu` that a frame draws into.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameImage {
    /// In physical pixels.
    pub size: Size,
    pub color: TextureId,
    pub depth_stencil: Option<TextureId>,
    /// Whether the host reads `depth_stencil` after the frame, so the frame
    /// stores it: false where it is the target's own, which nothing reads
    /// after the frame, and the frame discards.
    pub keeps_depth: bool,
    /// Whether `depth_stencil` can attach to another color texture for
    /// offscreen layer compositing (`false` for an OpenGL default framebuffer).
    pub depth_attachable_to_any_color: bool,
    /// Their formats, as the frame's pipelines name them.
    pub targets: TargetFormats,
}

/// A frame read back: premultiplied RGBA, in rows from the top.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FramePixels {
    /// In physical pixels.
    pub size: Size,
    /// Four bytes for each pixel, `size.width * 4` bytes for each row.
    pub data: Vec<u8>,
}

/// How one side of a shared texture waits for the other's GPU work on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SyncKind {
    /// The work has finished, so there is nothing to wait for.
    CpuComplete,
    /// A `GLsync` in the share group of both sides.
    OpenGlFence,
    /// The work went to the queue that both sides submit to, so work
    /// submitted to it later runs after it.
    QueueOrder,
    /// A timeline `VkSemaphore` and the value it reaches.
    VulkanTimelineSemaphore,
    /// A sync file descriptor, which signals once.
    SyncFd,
    /// An `MTLSharedEvent` and the value it reaches.
    MetalSharedEvent,
    /// A shared handle to an `ID3D12Fence` and the value it reaches.
    D3d12Fence,
}

impl SyncKind {
    /// Every kind, from the one that waits least to the one that waits most:
    /// queue order waits for nothing, a GPU object makes only the GPU wait,
    /// a sync file crosses APIs, and a finished frame makes the CPU wait.
    pub(crate) const BY_PREFERENCE: [SyncKind; 7] = [
        SyncKind::QueueOrder,
        SyncKind::OpenGlFence,
        SyncKind::VulkanTimelineSemaphore,
        SyncKind::MetalSharedEvent,
        SyncKind::D3d12Fence,
        SyncKind::SyncFd,
        SyncKind::CpuComplete,
    ];

    /// Whether a sync of this kind names an object to wait on.
    #[must_use]
    pub fn names_object(self) -> bool {
        !matches!(self, SyncKind::CpuComplete | SyncKind::QueueOrder)
    }

    fn bit(self) -> u8 {
        1 << self as u8
    }
}

/// A set of [`SyncKind`]s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SyncKinds(u8);

impl SyncKinds {
    pub const NONE: SyncKinds = SyncKinds(0);

    #[must_use]
    pub fn of(kinds: &[SyncKind]) -> SyncKinds {
        SyncKinds(kinds.iter().fold(0, |bits, kind| bits | kind.bit()))
    }

    #[must_use]
    pub fn contains(self, kind: SyncKind) -> bool {
        self.0 & kind.bit() != 0
    }

    #[must_use]
    pub(crate) fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[must_use]
    pub fn with(self, kind: SyncKind) -> SyncKinds {
        SyncKinds(self.0 | kind.bit())
    }

    #[must_use]
    pub fn union(self, other: SyncKinds) -> SyncKinds {
        SyncKinds(self.0 | other.0)
    }

    pub fn iter(self) -> impl Iterator<Item = SyncKind> {
        SyncKind::BY_PREFERENCE.into_iter().filter(move |kind| self.contains(*kind))
    }

    /// The kind of `self`, the ones a host accepts, that `supported` has and
    /// that waits least. A host that names none accepts a finished frame
    /// where `supported` has one, and queue order otherwise.
    #[must_use]
    pub fn pick(self, supported: SyncKinds) -> Option<SyncKind> {
        let accepted = if !self.is_empty() {
            self
        } else if supported.contains(SyncKind::CpuComplete) {
            SyncKinds::of(&[SyncKind::CpuComplete])
        } else {
            SyncKinds::of(&[SyncKind::QueueOrder])
        };
        SyncKind::BY_PREFERENCE.into_iter().find(|kind| accepted.contains(*kind) && supported.contains(*kind))
    }
}

/// The kinds of sync that a target and a host can use for the frames of a
/// texture that they share.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SyncPlan {
    /// The kinds with which the host can wait for a frame.
    pub producer: SyncKinds,
    /// The kinds with which the target can wait for the host's reads.
    pub consumer: SyncKinds,
}

/// A point in one side's GPU work that the other side waits for before it
/// uses a shared texture: the object to wait on, as an integer, for the
/// kinds that name one, and the value a timeline reaches.
///
/// For a producer sync returned by a frame, the target owns the underlying
/// object; do not close or destroy the raw descriptor, handle, or GPU object.
/// Native GPU sync objects (`VkSemaphore`, `MTLSharedEvent`, `GLsync`) and
/// GPU-side synchronization follow the acquired-frame contract: valid until the
/// frame is released or discarded, or until the target is cleared, replaced,
/// abandoned, or dropped. For `SyncFd` and `D3d12Fence`, the target drops its
/// per-frame sync file on release/teardown and its shared D3D12 fence on target
/// teardown, while an `AcquiredFrame` retains a [`SharedFd`] or
/// [`SharedHandle`] so the OS descriptor or NT handle (both its raw `handle`
/// number and its borrowed accessor, `producer_sync_fd` or
/// `producer_fence_handle`) stays open until the last owning reference drops,
/// including across target teardown; call `try_clone_to_owned()` when an
/// importing API takes ownership.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GpuSync {
    pub kind: SyncKind,
    pub handle: u64,
    pub value: u64,
}

impl GpuSync {
    /// A sync of a kind that names no object.
    #[must_use]
    pub fn of(kind: SyncKind) -> GpuSync {
        GpuSync { kind, handle: 0, value: 0 }
    }
}

/// A reference-counted Unix file descriptor shared between a target and any
/// frames that reference it.
///
/// Cloning keeps the descriptor open until the last clone drops, so borrowing
/// it through `std::os::fd::AsFd` stays I/O-safe even after the target is
/// resized, cleared, abandoned, or dropped. On non-Unix targets this wraps the
/// raw `i32` descriptor value.
#[derive(Clone, Debug)]
pub struct SharedFd {
    #[cfg(unix)]
    inner: std::sync::Arc<std::os::fd::OwnedFd>,
    #[cfg(not(unix))]
    raw: i32,
}

impl SharedFd {
    /// Wraps an owned Unix file descriptor for shared retention.
    #[cfg(unix)]
    #[must_use]
    pub fn new(fd: std::os::fd::OwnedFd) -> Self {
        Self { inner: std::sync::Arc::new(fd) }
    }

    /// The underlying raw file descriptor number.
    ///
    /// This `SharedFd` and its clones own the descriptor; do not close the
    /// returned value.
    #[must_use]
    pub fn as_raw(&self) -> i32 {
        #[cfg(unix)]
        {
            std::os::fd::AsRawFd::as_raw_fd(&*self.inner)
        }
        #[cfg(not(unix))]
        {
            self.raw
        }
    }
}

#[cfg(unix)]
impl From<std::os::fd::OwnedFd> for SharedFd {
    fn from(fd: std::os::fd::OwnedFd) -> Self {
        Self::new(fd)
    }
}

#[cfg(unix)]
impl std::os::fd::AsFd for SharedFd {
    fn as_fd(&self) -> std::os::fd::BorrowedFd<'_> {
        self.inner.as_fd()
    }
}

#[cfg(unix)]
impl std::os::fd::AsRawFd for SharedFd {
    fn as_raw_fd(&self) -> std::os::fd::RawFd {
        self.inner.as_raw_fd()
    }
}

impl PartialEq for SharedFd {
    fn eq(&self, other: &Self) -> bool {
        self.as_raw() == other.as_raw()
    }
}

impl Eq for SharedFd {}

impl std::hash::Hash for SharedFd {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_raw().hash(state);
    }
}

/// A reference-counted Windows NT `HANDLE` shared between a target and any
/// frames that reference it.
///
/// Cloning keeps the handle open until the last clone drops, so borrowing it
/// through `std::os::windows::io::AsHandle` stays I/O-safe even after the
/// target is resized, cleared, abandoned, or dropped. On non-Windows targets
/// this wraps the raw `u64` handle value.
#[derive(Clone, Debug)]
pub struct SharedHandle {
    #[cfg(windows)]
    inner: std::sync::Arc<std::os::windows::io::OwnedHandle>,
    #[cfg(not(windows))]
    raw: u64,
}

impl SharedHandle {
    /// Wraps an owned Windows NT handle for shared retention.
    #[cfg(windows)]
    #[must_use]
    pub fn new(handle: std::os::windows::io::OwnedHandle) -> Self {
        Self { inner: std::sync::Arc::new(handle) }
    }

    /// The underlying raw NT `HANDLE` value as an integer.
    ///
    /// This `SharedHandle` and its clones own the handle; do not close the
    /// returned value.
    #[must_use]
    pub fn as_raw(&self) -> u64 {
        #[cfg(windows)]
        {
            std::os::windows::io::AsRawHandle::as_raw_handle(&*self.inner) as usize as u64
        }
        #[cfg(not(windows))]
        {
            self.raw
        }
    }
}

#[cfg(windows)]
impl From<std::os::windows::io::OwnedHandle> for SharedHandle {
    fn from(handle: std::os::windows::io::OwnedHandle) -> Self {
        Self::new(handle)
    }
}

#[cfg(windows)]
impl std::os::windows::io::AsHandle for SharedHandle {
    fn as_handle(&self) -> std::os::windows::io::BorrowedHandle<'_> {
        self.inner.as_handle()
    }
}

#[cfg(windows)]
impl std::os::windows::io::AsRawHandle for SharedHandle {
    fn as_raw_handle(&self) -> std::os::windows::io::RawHandle {
        self.inner.as_raw_handle()
    }
}

impl PartialEq for SharedHandle {
    fn eq(&self, other: &Self) -> bool {
        self.as_raw() == other.as_raw()
    }
}

impl Eq for SharedHandle {}

impl std::hash::Hash for SharedHandle {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_raw().hash(state);
    }
}

/// The producer synchronization object handed off with a rendered frame.
///
/// For OS-backed sync kinds ([`SyncKind::SyncFd`] on Unix,
/// [`SyncKind::D3d12Fence`] on Windows), `ProducerSync` retains a [`SharedFd`]
/// or [`SharedHandle`] so [`gpu_sync`](Self::gpu_sync) and the typed borrowed
/// accessor (`as_fd` / `as_handle`) always name the same live OS object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProducerSync(ProducerSyncKind);

#[derive(Clone, Debug, PartialEq, Eq)]
enum ProducerSyncKind {
    QueueOrder,
    CpuComplete,
    OpenGlFence(u64),
    VulkanTimeline {
        handle: u64,
        value: u64,
    },
    MetalSharedEvent {
        handle: u64,
        value: u64,
    },
    #[cfg(unix)]
    SyncFd(SharedFd),
    #[cfg(windows)]
    D3d12Fence {
        handle: SharedHandle,
        value: u64,
    },
}

impl ProducerSync {
    /// A [`SyncKind::QueueOrder`] producer sync.
    #[must_use]
    pub fn queue_order() -> Self {
        Self(ProducerSyncKind::QueueOrder)
    }

    /// A [`SyncKind::CpuComplete`] producer sync.
    #[must_use]
    pub fn cpu_complete() -> Self {
        Self(ProducerSyncKind::CpuComplete)
    }

    /// A [`SyncKind::OpenGlFence`] producer sync for a `GLsync` handle.
    #[must_use]
    pub fn opengl_fence(handle: u64) -> Self {
        Self(ProducerSyncKind::OpenGlFence(handle))
    }

    /// A [`SyncKind::VulkanTimelineSemaphore`] producer sync for a timeline
    /// semaphore handle and signaled `value`.
    #[must_use]
    pub fn vulkan_timeline(handle: u64, value: u64) -> Self {
        Self(ProducerSyncKind::VulkanTimeline { handle, value })
    }

    /// A [`SyncKind::MetalSharedEvent`] producer sync for an `MTLSharedEvent`
    /// pointer and signaled `value`.
    #[must_use]
    pub fn metal_shared_event(handle: u64, value: u64) -> Self {
        Self(ProducerSyncKind::MetalSharedEvent { handle, value })
    }

    /// A [`SyncKind::SyncFd`] producer sync backed by `fd`.
    #[cfg(unix)]
    #[must_use]
    pub fn sync_fd(fd: SharedFd) -> Self {
        Self(ProducerSyncKind::SyncFd(fd))
    }

    /// A [`SyncKind::D3d12Fence`] producer sync backed by `handle` and
    /// signaled `value`.
    #[cfg(windows)]
    #[must_use]
    pub fn d3d12_fence(handle: SharedHandle, value: u64) -> Self {
        Self(ProducerSyncKind::D3d12Fence { handle, value })
    }

    /// The raw [`GpuSync`] view of this producer sync.
    #[must_use]
    pub fn gpu_sync(&self) -> GpuSync {
        match &self.0 {
            ProducerSyncKind::QueueOrder => GpuSync::of(SyncKind::QueueOrder),
            ProducerSyncKind::CpuComplete => GpuSync::of(SyncKind::CpuComplete),
            ProducerSyncKind::OpenGlFence(handle) => GpuSync { kind: SyncKind::OpenGlFence, handle: *handle, value: 0 },
            ProducerSyncKind::VulkanTimeline { handle, value } => {
                GpuSync { kind: SyncKind::VulkanTimelineSemaphore, handle: *handle, value: *value }
            }
            ProducerSyncKind::MetalSharedEvent { handle, value } => {
                GpuSync { kind: SyncKind::MetalSharedEvent, handle: *handle, value: *value }
            }
            #[cfg(unix)]
            ProducerSyncKind::SyncFd(fd) => GpuSync { kind: SyncKind::SyncFd, handle: fd.as_raw() as u64, value: 0 },
            #[cfg(windows)]
            ProducerSyncKind::D3d12Fence { handle, value } => {
                GpuSync { kind: SyncKind::D3d12Fence, handle: handle.as_raw(), value: *value }
            }
        }
    }

    /// Borrows the retained Unix sync file descriptor when this is a
    /// [`SyncKind::SyncFd`] sync.
    #[cfg(unix)]
    #[must_use]
    pub fn as_fd(&self) -> Option<std::os::fd::BorrowedFd<'_>> {
        match &self.0 {
            ProducerSyncKind::SyncFd(fd) => Some(std::os::fd::AsFd::as_fd(fd)),
            _ => None,
        }
    }

    /// Borrows the retained Windows NT fence handle when this is a
    /// [`SyncKind::D3d12Fence`] sync.
    #[cfg(windows)]
    #[must_use]
    pub fn as_handle(&self) -> Option<std::os::windows::io::BorrowedHandle<'_>> {
        match &self.0 {
            ProducerSyncKind::D3d12Fence { handle, .. } => Some(std::os::windows::io::AsHandle::as_handle(handle)),
            _ => None,
        }
    }
}

/// What the host's reads of a frame's texture end with, which a target
/// waits for before it draws into the texture again. The target takes the
/// sync file, or the `GLsync` that `sync` names; dropping it closes the sync
/// file.
#[derive(Debug)]
pub struct ConsumerSync {
    /// The kind, and the timeline or the `GLsync` with its value. A sync
    /// file's descriptor is `sync_file`.
    pub sync: GpuSync,
    #[cfg(unix)]
    pub sync_file: Option<std::os::fd::OwnedFd>,
}

impl ConsumerSync {
    /// A sync of a kind that names no object, or names one that the host
    /// keeps.
    #[must_use]
    pub fn of(sync: GpuSync) -> ConsumerSync {
        ConsumerSync {
            sync,
            #[cfg(unix)]
            sync_file: None,
        }
    }
}

/// Where a frame's image went when its frame ended.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Handoff {
    /// A window or surface shows it.
    Presented,
    /// The target keeps it, for its owner to read back.
    ReadBack,
    /// The host's texture at `slot` of its ring holds it, once the host
    /// waits for `sync`. The object `sync` names stays the target's until
    /// the host gives the slot back.
    GivenBack { slot: usize, sync: ProducerSync },
    /// The target's own image at `slot` of its exported ring holds it, for
    /// the host to acquire and read once it waits for `sync`. The image and
    /// the object `sync` names stay the target's until the host gives the
    /// slot back.
    Queued { slot: usize, sync: ProducerSync },
    /// Nothing took it: the target had no image to hand off.
    Dropped,
}

/// A target that a renderer draws frames into: a window's swapchain, or an
/// image of the library's that is read back. It belongs to the thread that
/// built it, and each call takes the `Gpu` of the backend it was built on.
pub trait FrameTarget {
    /// The `Gpu` of the target's backend, whose textures the target's
    /// frames are.
    type Gpu: Gpu + ?Sized;

    /// Begins a frame, and returns the textures of `gpu` that the renderer
    /// draws it into, or `None` when the target has nothing to draw into
    /// now: it has no surface, or the surface is hidden or out of date. The
    /// caller then skips the frame. Until [`end_frame`](Self::end_frame),
    /// each call returns the same image, so a caller may begin a frame and
    /// leave it for the next one.
    fn begin_frame(&mut self, gpu: &mut Self::Gpu) -> Option<FrameImage>;

    /// Submits the frame's work on `gpu` and hands the frame's image off, once
    /// the renderer has encoded the frame's passes.
    ///
    /// Returns [`Handoff::Dropped`] when there is no image to hand off (for
    /// example, no frame was begun, or the surface is occluded or out of date),
    /// and `Err` when flushing, synchronizing, or presenting the frame fails.
    fn end_frame(&mut self, gpu: &mut Self::Gpu) -> Result<Handoff, Error>;

    /// Draws the next frames at `size` physical pixels. A target whose
    /// textures the host or the target's owner sizes ignores it.
    fn resize(&mut self, gpu: &mut Self::Gpu, size: Size) {
        let _ = (gpu, size);
    }

    /// Destroys the target's textures of `gpu`, after which the target
    /// draws no more frames. A target dropped without it leaves them to the
    /// `Gpu`, which frees them when it drops.
    fn tear_down(&mut self, gpu: &mut Self::Gpu);
}
