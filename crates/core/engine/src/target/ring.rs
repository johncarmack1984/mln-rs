//! Borrowed and exported texture-ring slot bookkeeping and acquired frames.

use std::fmt;

use mln_gfx::ProducerSync;
use mln_style::error::Error;

use super::device::{BorrowedRing, ConsumerSync, FrameTexture, GpuSync, SyncKind, SyncKinds};
use super::frame::FrameResult;

/// A frame rendered into a borrowed or exported texture ring that the host has
/// acquired from [`crate::Map::acquire_frame`].
///
/// `AcquiredFrame` is plain owned data (`Send` on native targets), so a host
/// can pass it to another thread (for example a UI or compositor thread) to
/// sample its texture and pass it back to [`crate::Map::release_frame`] or
/// [`crate::Map::discard_frame`] on the map's thread.
///
/// **Ownership and lifetimes:** The target owns the primary OS objects behind
/// [`texture`](Self::texture) and [`producer_sync`](Self::producer_sync); do
/// not close or destroy raw file descriptors, handles, or GPU objects. GPU-side
/// access to the frame's contents and raw native objects (`IOSurfaceRef`,
/// `AHardwareBuffer*`, `VkSemaphore`, `MTLSharedEvent`, `GLsync`) stay valid
/// until the frame is released or discarded, or until the map's target is
/// cleared, replaced, abandoned, or dropped (an exported-ring resize retires
/// held slots so their previous generation stays alive until released or
/// discarded).
///
/// On Unix and Windows, [`SharedFd`](super::SharedFd) and
/// [`SharedHandle`](super::SharedHandle) inside the frame (`DmaBuf`,
/// `OpaqueFd`, `SyncFd`, `DxgiSharedTexture`, `D3d12Fence`) keep those OS descriptors and NT handles open until the last owning reference
/// drops (both the target/slot and any held frames or clones), so both borrowed
/// accessors and their raw descriptor/handle numbers stay open even across
/// target teardown. Call `try_clone_to_owned()` on the borrowed handle when
/// passing ownership to an importing API.
///
/// **Slot reuse:** Within one exported-ring generation (between resizes,
/// `release_target`/`restore_exported`, or target replacement), a slot keeps
/// the same backing image and fd/handle across frames, so hosts may cache
/// imports per `(frame.result().generation, frame.slot())` within a map
/// (`frame.result().generation` advances on every reallocation, including
/// same-size restoration).
#[must_use = "release or discard an acquired frame so its ring slot can be reused"]
pub struct AcquiredFrame {
    pub(crate) ring_id: u64,
    slot: usize,
    result: FrameResult,
    producer_sync: ProducerSync,
    texture: Option<FrameTexture>,
    consumer_sync_kinds: SyncKinds,
}

impl fmt::Debug for AcquiredFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AcquiredFrame")
            .field("slot", &self.slot)
            .field("result", &self.result)
            .field("producer_sync", &self.producer_sync.gpu_sync())
            .field("texture", &self.texture)
            .field("consumer_sync_kinds", &self.consumer_sync_kinds)
            .finish_non_exhaustive()
    }
}

impl AcquiredFrame {
    pub(crate) fn new(ring_id: u64, slot: usize, published: PublishedFrame, consumer_sync_kinds: SyncKinds) -> Self {
        Self {
            ring_id,
            slot,
            result: published.result,
            producer_sync: published.sync,
            texture: published.texture,
            consumer_sync_kinds,
        }
    }

    /// The index of the frame's texture in the ring.
    #[must_use]
    pub fn slot(&self) -> usize {
        self.slot
    }

    /// The [`FrameResult`] of the render that produced this frame.
    #[must_use]
    pub fn result(&self) -> &FrameResult {
        &self.result
    }

    /// What to wait for before reading the frame's texture.
    ///
    /// Native GPU sync objects (`VkSemaphore`, `MTLSharedEvent`, `GLsync`) and
    /// GPU-side waits belong to the target and stay valid until the frame is
    /// released or discarded, or until the target is cleared, replaced,
    /// abandoned, or dropped; do not close or destroy raw descriptors, handles,
    /// or GPU objects. For [`SyncKind::SyncFd`] and [`SyncKind::D3d12Fence`],
    /// this frame retains the underlying OS handle so both `handle` and
    /// `producer_sync_fd` / `producer_fence_handle` stay open until the last
    /// owning reference drops, including across target teardown (see the
    /// type-level docs on [`AcquiredFrame`] and [`GpuSync`]).
    #[must_use]
    pub fn producer_sync(&self) -> GpuSync {
        self.producer_sync.gpu_sync()
    }

    /// The texture or exported image that holds this frame.
    #[must_use]
    pub fn texture(&self) -> Option<&FrameTexture> {
        self.texture.as_ref()
    }

    /// Borrows the file descriptor of dmabuf `plane`, when this frame holds an
    /// [`ExportedImage::DmaBuf`](super::ExportedImage::DmaBuf).
    ///
    /// Call [`std::os::fd::BorrowedFd::try_clone_to_owned`] if your importing
    /// API takes ownership of the descriptor.
    #[cfg(unix)]
    #[must_use]
    pub fn dma_buf_plane_fd(&self, plane: usize) -> Option<std::os::fd::BorrowedFd<'_>> {
        self.texture.as_ref()?.dma_buf_plane_fd(plane)
    }

    /// Borrows the opaque memory file descriptor, when this frame holds an
    /// [`ExportedImage::OpaqueFd`](super::ExportedImage::OpaqueFd).
    ///
    /// Call [`std::os::fd::BorrowedFd::try_clone_to_owned`] if your importing
    /// API takes ownership of the descriptor.
    #[cfg(unix)]
    #[must_use]
    pub fn opaque_fd(&self) -> Option<std::os::fd::BorrowedFd<'_>> {
        self.texture.as_ref()?.opaque_fd()
    }

    /// Borrows the producer sync file descriptor, when
    /// [`producer_sync`](Self::producer_sync) has kind [`SyncKind::SyncFd`].
    ///
    /// Call [`std::os::fd::BorrowedFd::try_clone_to_owned`] if your importing
    /// API takes ownership of the descriptor.
    #[cfg(unix)]
    #[must_use]
    pub fn producer_sync_fd(&self) -> Option<std::os::fd::BorrowedFd<'_>> {
        self.producer_sync.as_fd()
    }

    /// Borrows the DXGI shared NT handle, when this frame holds an
    /// [`ExportedImage::DxgiSharedTexture`](super::ExportedImage::DxgiSharedTexture).
    ///
    /// Call [`std::os::windows::io::BorrowedHandle::try_clone_to_owned`] if
    /// your importing API takes ownership of the handle.
    #[cfg(windows)]
    #[must_use]
    pub fn dxgi_shared_handle(&self) -> Option<std::os::windows::io::BorrowedHandle<'_>> {
        self.texture.as_ref()?.dxgi_shared_handle()
    }

    /// Borrows the shared D3D12 fence NT handle, when
    /// [`producer_sync`](Self::producer_sync) has kind [`SyncKind::D3d12Fence`].
    ///
    /// Call [`std::os::windows::io::BorrowedHandle::try_clone_to_owned`] if
    /// your importing API takes ownership of the handle.
    #[cfg(windows)]
    #[must_use]
    pub fn producer_fence_handle(&self) -> Option<std::os::windows::io::BorrowedHandle<'_>> {
        self.producer_sync.as_handle()
    }

    /// The kinds of consumer sync accepted by [`crate::Map::release_frame`]
    /// for this frame.
    #[must_use]
    pub fn consumer_sync_kinds(&self) -> SyncKinds {
        self.consumer_sync_kinds
    }

    /// Whether [`crate::Map::release_frame`] accepts a consumer sync of `kind`
    /// for this frame.
    #[must_use]
    pub fn accepts(&self, kind: SyncKind) -> bool {
        self.consumer_sync_kinds.contains(kind)
    }
}

/// Error returned by [`crate::Map::release_frame`].
///
/// When validation fails before the frame is consumed (such as a frame
/// belonging to another map/target, or an unsupported consumer sync kind),
/// [`frame`](Self::frame) and [`consumer`](Self::consumer) are returned intact
/// so the caller can retry or discard the frame without losing the slot.
#[derive(Debug)]
pub struct ReleaseFrameError {
    /// Why releasing the frame failed.
    pub error: Error,
    /// The unconsumed frame, when validation failed before releasing the slot.
    pub frame: Option<AcquiredFrame>,
    /// The unconsumed consumer sync, returned alongside [`Self::frame`].
    pub consumer: Option<ConsumerSync>,
}

impl fmt::Display for ReleaseFrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.error.fmt(f)
    }
}

impl std::error::Error for ReleaseFrameError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

/// Error returned by [`crate::Map::discard_frame`] when the frame does not
/// belong to the map's currently attached ring.
#[derive(Debug)]
pub struct DiscardFrameError {
    /// Why discarding the frame failed.
    pub error: Error,
    /// The unconsumed frame, so the caller can return it to its owning map.
    pub frame: AcquiredFrame,
}

impl fmt::Display for DiscardFrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.error.fmt(f)
    }
}

impl std::error::Error for DiscardFrameError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

/// A frame rendered into a ring slot, paired with its producer sync and
/// texture metadata, waiting to be acquired by the host.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct PublishedFrame {
    pub result: FrameResult,
    pub sync: ProducerSync,
    pub texture: Option<FrameTexture>,
}

/// Which slot of a texture ring the next frame should render into.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingPick {
    /// No slot needed for this frame.
    None,
    /// The ring's texture at this slot, which is now marked as rendering.
    Slot(usize),
    /// Every non-quarantined slot is currently acquired or rendering.
    Full,
    /// Every slot is quarantined and may not be rendered into again until the
    /// ring is released or replaced with different textures.
    Quarantined,
}

/// Per-slot state of a borrowed or exported texture ring.
#[derive(Clone, Debug, Default)]
struct RingSlot {
    /// The newest frame rendered into this slot that the host hasn't acquired.
    frame: Option<PublishedFrame>,
    acquired: bool,
    rendering: bool,
    /// The host's GPU may still read the texture, so the target renders into
    /// it no more, even if a replacement ring names it again, until a release
    /// of the ring.
    quarantined: bool,
    /// The host holds an exported ring's image from before a resize, which
    /// gave the slot a new image that never reached the host: discarding or
    /// failing to release the old image quarantines nothing.
    retired: bool,
}

impl RingSlot {
    fn busy(&self) -> bool {
        self.acquired || self.rendering || self.quarantined
    }
}

/// Pure slot state machine for borrowed and exported texture rings, shared by
/// [`crate::Map`] and FFI runtime adapters.
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct RingState {
    slots: Vec<RingSlot>,
    /// Next slot index to try first, so freed slots with pending consumer GPU
    /// fences are reused last instead of immediately ping-ponging on slot 0.
    next: usize,
}

impl RingState {
    /// Creates a ring state with `depth` empty slots (or `0` for non-ring
    /// targets).
    #[must_use]
    pub fn new(depth: usize) -> Self {
        Self { slots: vec![RingSlot::default(); depth], next: 0 }
    }

    /// Number of slots in the ring.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.slots.len()
    }

    /// Whether this state has no ring slots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Number of slots currently acquired by the host.
    #[must_use]
    pub fn acquired_count(&self) -> usize {
        self.slots.iter().filter(|slot| slot.acquired).count()
    }

    /// Whether the ring is non-empty and every slot is quarantined.
    #[must_use]
    pub fn all_quarantined(&self) -> bool {
        !self.slots.is_empty() && self.slots.iter().all(|slot| slot.quarantined)
    }

    /// Reports a quarantined ring even when idle. Only a draw reserves a
    /// slot and evicts an unacquired frame.
    pub fn pick_slot(&mut self, draw: bool) -> RingPick {
        if self.all_quarantined() {
            return RingPick::Quarantined;
        }
        if !draw || self.slots.is_empty() {
            return RingPick::None;
        }
        let len = self.slots.len();
        let start = self.next % len;
        let ordered = (start..len).chain(0..start).map(|index| (index, &self.slots[index]));
        let free = ordered.filter(|(_, slot)| !slot.busy());
        let index = free
            .clone()
            .find(|(_, slot)| slot.frame.is_none())
            .or_else(|| {
                free.min_by_key(|(_, slot)| slot.frame.as_ref().map_or(0, |frame| frame.result.frame_generation))
            })
            .map(|(index, _)| index);
        let Some(index) = index else {
            return RingPick::Full;
        };
        let slot = &mut self.slots[index];
        slot.rendering = true;
        slot.frame = None;
        self.next = (index + 1) % len;
        RingPick::Slot(index)
    }

    /// Finishes rendering into `slot`, clearing its `rendering` flag and
    /// publishing `published` (if any) for the host to acquire.
    pub fn finish_slot(&mut self, slot: usize, published: Option<PublishedFrame>) {
        if let Some(entry) = self.slots.get_mut(slot) {
            entry.rendering = false;
            entry.frame = published;
        }
    }

    /// Takes the newest unacquired frame rendered into the ring, discarding
    /// any older unacquired frames so the host always receives the latest one.
    pub fn acquire(&mut self, id: u64, target: super::TargetKind) -> Result<Option<AcquiredFrame>, Error> {
        let plan = target.ring().ok_or_else(|| Error::unsupported("only a ring target exposes acquired frames"))?;
        Ok(self.acquire_newest().map(|(slot, frame)| AcquiredFrame::new(id, slot, frame, plan.consumer)))
    }

    fn acquire_newest(&mut self) -> Option<(usize, PublishedFrame)> {
        let newest = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| !slot.acquired && slot.frame.is_some())
            .max_by_key(|(_, slot)| slot.frame.as_ref().map_or(0, |frame| frame.result.frame_generation))
            .map(|(index, _)| index)?;
        for (other, slot) in self.slots.iter_mut().enumerate() {
            if other != newest && !slot.acquired {
                slot.frame = None;
            }
        }
        let slot = &mut self.slots[newest];
        let frame = slot.frame.take()?;
        slot.acquired = true;
        Some((newest, frame))
    }

    /// Completes releasing `slot` with a consumer sync of `kind`.
    ///
    /// Without a successful wait the host's GPU may still be reading the
    /// texture, so quarantine it unless the slot was retired or the CPU waited.
    pub fn finish_release(
        &mut self,
        slot: usize,
        kind: SyncKind,
        outcome: super::SlotReleaseOutcome,
    ) -> Result<(), Error> {
        self.complete_release(slot, Some(kind), matches!(outcome, super::SlotReleaseOutcome::Released));
        match outcome {
            super::SlotReleaseOutcome::Failed(error) => Err(error),
            _ => Ok(()),
        }
    }

    /// Return a slot after a sync wait, or after teardown prevented the wait.
    pub fn complete_release(&mut self, slot: usize, kind: Option<SyncKind>, succeeded: bool) {
        if let Some(entry) = self.slots.get_mut(slot) {
            entry.acquired = false;
            let unsafe_wait = kind.is_none_or(|kind| kind != SyncKind::CpuComplete);
            entry.quarantined |= !succeeded && unsafe_wait && !entry.retired;
            entry.retired = false;
        }
    }

    /// Marks `slot` as discarded without a consumer sync, quarantining it
    /// unless it was retired by an exported-ring resize.
    pub fn mark_discarded(&mut self, slot: usize) {
        if let Some(entry) = self.slots.get_mut(slot) {
            entry.acquired = false;
            entry.quarantined = !entry.retired;
            entry.retired = false;
        }
    }

    /// Updates slot state after replacing a borrowed ring with `new` (which
    /// previously used `old`).
    ///
    /// Clears unacquired frames and preserves quarantine on any slot whose
    /// texture matches a quarantined slot in `old`.
    pub fn on_set_ring(&mut self, old: Option<&BorrowedRing>, new: &BorrowedRing) {
        let quarantined: Vec<bool> = (0..self.slots.len())
            .map(|slot| {
                old.is_some_and(|old| {
                    self.slots
                        .iter()
                        .enumerate()
                        .any(|(old_slot, entry)| entry.quarantined && new.same_texture(slot, old, old_slot))
                })
            })
            .collect();
        for (entry, quarantined) in self.slots.iter_mut().zip(quarantined) {
            entry.frame = None;
            entry.quarantined = quarantined;
        }
    }

    /// Returns the indices of slots currently acquired by the host.
    #[must_use]
    pub fn held_slots(&self) -> Vec<usize> {
        self.slots.iter().enumerate().filter(|(_, slot)| slot.acquired).map(|(index, _)| index).collect()
    }

    /// Updates slot state after an exported ring allocated new images:
    /// clears unacquired frames, marks acquired slots as retired (their old
    /// images live in a retired generation), and clears quarantine on
    /// unacquired slots (which now back fresh images).
    pub fn on_exported_resized(&mut self) {
        for slot in &mut self.slots {
            if slot.acquired {
                slot.retired = true;
            } else {
                slot.frame = None;
                slot.quarantined = false;
            }
        }
    }

    /// Clears all unacquired frames and quarantine flags (for example after
    /// releasing or restoring a ring's textures/images).
    pub fn reset_slots(&mut self) {
        for slot in &mut self.slots {
            slot.frame = None;
            slot.quarantined = false;
        }
        self.next = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::{DemandOrigin, FrameDisposition};

    fn published(frame_generation: u64) -> PublishedFrame {
        PublishedFrame {
            result: FrameResult {
                disposition: FrameDisposition::Rendered,
                origin: DemandOrigin::Host(0),
                map_update_generation: frame_generation,
                generation: 1,
                frame_generation,
                needs_repaint: false,
                view: None,
                mode: crate::RenderMode::Full,
                transform: None,
            },
            sync: ProducerSync::queue_order(),
            texture: None,
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn acquired_frame_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<AcquiredFrame>();
    }

    #[test]
    fn picks_empty_slots_then_overwrites_oldest_and_acquires_newest() {
        let mut ring = RingState::new(3);
        assert_eq!(ring.depth(), 3);
        assert_eq!(ring.acquired_count(), 0);

        // Render into all 3 slots without acquiring.
        for generation in 1..=3 {
            let RingPick::Slot(slot) = ring.pick_slot(true) else { panic!("expected slot") };
            assert_eq!(slot, (generation - 1) as usize);
            ring.finish_slot(slot, Some(published(generation)));
        }

        // 4th render overwrites slot 0 (oldest unacquired frame, gen 1).
        assert_eq!(ring.pick_slot(true), RingPick::Slot(0));
        ring.finish_slot(0, Some(published(4)));

        // Acquiring returns the newest (slot 0, gen 4) and discards older unacquired frames.
        let (slot, frame) = ring.acquire_newest().expect("acquire newest");
        assert_eq!(slot, 0);
        assert_eq!(frame.result.frame_generation, 4);
        assert_eq!(ring.acquired_count(), 1);
        assert!(ring.acquire_newest().is_none());
    }

    #[test]
    fn full_ring_and_quarantine_transitions() {
        let mut ring = RingState::new(2);

        // Acquire both slots.
        for generation in 1..=2 {
            let RingPick::Slot(slot) = ring.pick_slot(true) else { panic!("expected slot") };
            ring.finish_slot(slot, Some(published(generation)));
            let (acquired_slot, _) = ring.acquire_newest().expect("acquire");
            assert_eq!(acquired_slot, slot);
        }
        assert_eq!(ring.acquired_count(), 2);
        assert_eq!(ring.pick_slot(true), RingPick::Full);

        // Discard slot 0 -> quarantined; release slot 1 cleanly -> reusable.
        ring.mark_discarded(0);
        ring.complete_release(1, Some(SyncKind::QueueOrder), true);
        assert_eq!(ring.acquired_count(), 0);
        assert!(!ring.all_quarantined());
        assert_eq!(ring.pick_slot(true), RingPick::Slot(1));
        ring.finish_slot(1, Some(published(3)));
        let (slot, _) = ring.acquire_newest().expect("acquire slot 1");
        assert_eq!(slot, 1);

        // Failed non-CpuComplete release quarantines slot 1 too -> all quarantined.
        ring.complete_release(1, Some(SyncKind::QueueOrder), false);
        assert!(ring.all_quarantined());
        assert_eq!(ring.pick_slot(true), RingPick::Quarantined);

        // Reset clears quarantine.
        ring.reset_slots();
        assert!(!ring.all_quarantined());
        assert_eq!(ring.pick_slot(true), RingPick::Slot(0));
    }

    #[test]
    fn exported_resize_retires_held_slots_without_quarantining_on_discard() {
        let mut ring = RingState::new(2);
        assert_eq!(ring.pick_slot(true), RingPick::Slot(0));
        ring.finish_slot(0, Some(published(1)));
        let (slot, _) = ring.acquire_newest().expect("acquire 0");
        assert_eq!(slot, 0);

        // Quarantine slot 1 before resize.
        assert_eq!(ring.pick_slot(true), RingPick::Slot(1));
        ring.finish_slot(1, Some(published(2)));
        let _ = ring.acquire_newest().expect("acquire 1");
        ring.mark_discarded(1);

        // Exported resize keeps slot 0 held, frees quarantine on unacquired slot 1.
        assert_eq!(ring.held_slots(), vec![0]);
        ring.on_exported_resized();
        assert!(!ring.all_quarantined());
        assert_eq!(ring.pick_slot(true), RingPick::Slot(1));
        ring.finish_slot(1, None);

        // Discarding retired slot 0 does NOT quarantine the fresh slot 0 image.
        ring.mark_discarded(0);
        assert_eq!(ring.acquired_count(), 0);
        assert_eq!(ring.pick_slot(true), RingPick::Slot(0));
    }

    #[test]
    fn pick_slot_rotates_past_recently_released_slot() {
        let mut ring = RingState::new(4);
        assert_eq!(ring.pick_slot(true), RingPick::Slot(0));
        ring.finish_slot(0, Some(published(1)));
        let (slot, _) = ring.acquire_newest().expect("acquire slot 0");
        assert_eq!(slot, 0);
        ring.complete_release(0, Some(SyncKind::SyncFd), true);

        // Even though slot 0 is free, pick_slot advances to idle slots 1..3
        // before wrapping back to slot 0 (whose consumer fence may still be pending).
        for expected in [1, 2, 3, 0] {
            assert_eq!(ring.pick_slot(true), RingPick::Slot(expected));
            ring.finish_slot(expected, Some(published(expected as u64 + 2)));
            let (acquired, _) = ring.acquire_newest().expect("acquire");
            assert_eq!(acquired, expected);
            ring.complete_release(expected, Some(SyncKind::SyncFd), true);
        }
    }

    #[cfg(unix)]
    #[test]
    fn exported_frame_retains_unix_fds_after_owner_drops() {
        use std::os::fd::{AsFd as _, OwnedFd};

        use mln_gfx::{DmaBufPlane, ExportedImage, FrameDepth, NativeTexture, SharedFd};

        use crate::target::FrameTextureKind;

        let make_fd = || -> SharedFd {
            let (reader, _writer) = std::io::pipe().expect("pipe");
            SharedFd::new(OwnedFd::from(reader))
        };

        let plane_fd = make_fd();
        let sync_fd = make_fd();
        let depth_fd = make_fd();

        let depth = FrameDepth {
            texture: NativeTexture::OpenGl { texture: 1, target: 0x0DE1, internal_format: 0 },
            export: Some(ExportedImage::OpaqueFd {
                fd: depth_fd.clone(),
                allocation_size: 64,
                dedicated: true,
                format: 0,
            }),
        };
        let texture = FrameTexture {
            size: mln_gfx::Size::new(16, 16),
            kind: FrameTextureKind::Exported(ExportedImage::DmaBuf {
                fourcc: mln_gfx::export::DRM_FORMAT_ABGR8888,
                modifier: 0,
                planes: vec![DmaBufPlane { fd: plane_fd.clone(), offset: 0, stride: 64 }],
            }),
            native: None,
            depth: Some(depth),
        };
        let mut pub_frame = published(1);
        pub_frame.sync = ProducerSync::sync_fd(sync_fd.clone());
        pub_frame.texture = Some(texture);
        let frame = AcquiredFrame::new(1, 0, pub_frame, SyncKinds::of(&[SyncKind::SyncFd]));

        // Dropping the target's own references leaves the frame's borrowed fds open and duplicable.
        drop((plane_fd, sync_fd, depth_fd));

        assert!(frame.dma_buf_plane_fd(0).expect("plane 0").try_clone_to_owned().is_ok());
        assert!(frame.producer_sync_fd().expect("sync").try_clone_to_owned().is_ok());
        let Some(ExportedImage::OpaqueFd { fd, .. }) =
            frame.texture().and_then(|t| t.depth.as_ref()).and_then(|d| d.export.as_ref())
        else {
            panic!("expected exported depth");
        };
        assert!(fd.as_fd().try_clone_to_owned().is_ok());
    }

    #[cfg(windows)]
    #[test]
    fn exported_frame_retains_windows_handles_after_owner_drops() {
        use std::os::windows::io::OwnedHandle;

        use mln_gfx::{ExportedImage, SharedHandle};

        use crate::target::FrameTextureKind;

        let make_handle = || -> SharedHandle {
            let (reader, _writer) = std::io::pipe().expect("pipe");
            SharedHandle::new(OwnedHandle::from(reader))
        };

        let texture_handle = make_handle();
        let fence_handle = make_handle();

        let texture = FrameTexture {
            size: mln_gfx::Size::new(16, 16),
            kind: FrameTextureKind::Exported(ExportedImage::DxgiSharedTexture {
                handle: texture_handle.clone(),
                format: 87,
            }),
            native: None,
            depth: None,
        };
        let mut pub_frame = published(1);
        pub_frame.sync = ProducerSync::d3d12_fence(fence_handle.clone(), 3);
        pub_frame.texture = Some(texture);
        let frame = AcquiredFrame::new(1, 0, pub_frame, SyncKinds::of(&[SyncKind::D3d12Fence]));

        drop((texture_handle, fence_handle));

        assert!(frame.dxgi_shared_handle().expect("dxgi handle").try_clone_to_owned().is_ok());
        assert!(frame.producer_fence_handle().expect("fence handle").try_clone_to_owned().is_ok());
    }
}
