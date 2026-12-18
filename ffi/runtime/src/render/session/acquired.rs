use std::sync::Arc;

use mln_engine::target::{AcquiredFrame as EngineFrame, FrameResult};
use mln_style::error::Error;

use super::RenderSessionState;
use super::shared::{SessionShared, SessionState};
#[cfg(not(target_family = "wasm"))]
use crate::render::target::Driver;
use crate::render::target::{ConsumerSync, FrameTexture, GpuSync, SyncKind};

/// A frame of a borrowed ring that the host acquired, until it gives it
/// back. Dropping it gives it back as [`release`](Self::release) with
/// [`SyncKind::CpuComplete`] does.
pub struct AcquiredFrame {
    pub(super) shared: Arc<SessionShared>,
    pub(super) frame: EngineFrame,
    pub(super) done: bool,
}

impl std::fmt::Debug for AcquiredFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AcquiredFrame").field("frame", &self.frame).finish_non_exhaustive()
    }
}

impl AcquiredFrame {
    /// The index of the frame's texture in the ring.
    #[must_use]
    pub fn slot(&self) -> usize {
        self.frame.slot()
    }

    /// The result of the demand that rendered the frame.
    #[must_use]
    pub fn result(&self) -> &FrameResult {
        self.frame.result()
    }

    /// What to wait for before reading the frame's texture. Raw GPU objects
    /// (`VkSemaphore`, `MTLSharedEvent`, `GLsync`) and GPU-side waits belong to
    /// the session and stay valid until the frame is given back or the session
    /// fails or is detached, abandoned, or disposed (or while a [`FrameView`]
    /// from [`view`](Self::view) is open); do not close or destroy raw
    /// descriptors, handles, or GPU objects. For `SyncFd` and `D3d12Fence`,
    /// this frame retains the underlying OS handle so both its raw `handle`
    /// number and `producer_sync_fd` / `producer_fence_handle` stay open until
    /// this frame drops, even across session teardown.
    #[must_use]
    pub fn producer_sync(&self) -> GpuSync {
        self.frame.producer_sync()
    }

    /// The host's texture that holds the frame.
    #[must_use]
    pub fn texture(&self) -> Option<&FrameTexture> {
        self.frame.texture()
    }

    /// Borrows the file descriptor of dmabuf `plane`, when this frame holds an
    /// [`ExportedImage::DmaBuf`](crate::ExportedImage::DmaBuf).
    ///
    /// Call [`std::os::fd::BorrowedFd::try_clone_to_owned`] if your importing
    /// API takes ownership of the descriptor.
    #[cfg(unix)]
    #[must_use]
    pub fn dma_buf_plane_fd(&self, plane: usize) -> Option<std::os::fd::BorrowedFd<'_>> {
        self.frame.dma_buf_plane_fd(plane)
    }

    /// Borrows the opaque memory file descriptor, when this frame holds an
    /// [`ExportedImage::OpaqueFd`](crate::ExportedImage::OpaqueFd).
    ///
    /// Call [`std::os::fd::BorrowedFd::try_clone_to_owned`] if your importing
    /// API takes ownership of the descriptor.
    #[cfg(unix)]
    #[must_use]
    pub fn opaque_fd(&self) -> Option<std::os::fd::BorrowedFd<'_>> {
        self.frame.opaque_fd()
    }

    /// Borrows the producer sync file descriptor, when
    /// [`producer_sync`](Self::producer_sync) has kind [`SyncKind::SyncFd`].
    ///
    /// Call [`std::os::fd::BorrowedFd::try_clone_to_owned`] if your importing
    /// API takes ownership of the descriptor.
    #[cfg(unix)]
    #[must_use]
    pub fn producer_sync_fd(&self) -> Option<std::os::fd::BorrowedFd<'_>> {
        self.frame.producer_sync_fd()
    }

    /// Borrows the DXGI shared NT handle, when this frame holds an
    /// [`ExportedImage::DxgiSharedTexture`](crate::ExportedImage::DxgiSharedTexture).
    ///
    /// Call [`std::os::windows::io::BorrowedHandle::try_clone_to_owned`] if
    /// your importing API takes ownership of the handle.
    #[cfg(windows)]
    #[must_use]
    pub fn dxgi_shared_handle(&self) -> Option<std::os::windows::io::BorrowedHandle<'_>> {
        self.frame.dxgi_shared_handle()
    }

    /// Borrows the shared D3D12 fence NT handle, when
    /// [`producer_sync`](Self::producer_sync) has kind [`SyncKind::D3d12Fence`].
    ///
    /// Call [`std::os::windows::io::BorrowedHandle::try_clone_to_owned`] if
    /// your importing API takes ownership of the handle.
    #[cfg(windows)]
    #[must_use]
    pub fn producer_fence_handle(&self) -> Option<std::os::windows::io::BorrowedHandle<'_>> {
        self.frame.producer_fence_handle()
    }

    /// Whether [`release`](Self::release) takes a sync of `kind`.
    #[must_use]
    pub fn accepts(&self, kind: SyncKind) -> bool {
        self.frame.accepts(kind)
    }

    /// Opens a view of the frame, which keeps the frame's texture and sync
    /// objects in place until the view drops: an
    /// [`abandon_target`](crate::Map::abandon_target) fails while one is open, and a
    /// dispose of the map keeps them until the last view ends. Keep the
    /// frame until its views end.
    ///
    /// Fails with [`ErrorKind::TargetLost`](mln_style::error::ErrorKind) once the
    /// session can no longer render.
    pub fn view(&self) -> Result<FrameView, Error> {
        let mut state = self.shared.state.lock();
        if !state.accepts_views() {
            return Err(Error::target_lost("the render session failed, or was detached, abandoned, or disposed"));
        }
        state.views += 1;
        Ok(FrameView { shared: Arc::clone(&self.shared) })
    }

    /// Whether the session can still render: the frame's objects stay valid
    /// until it ends.
    #[must_use]
    pub fn session_live(&self) -> bool {
        self.shared.state.lock().accepts_views()
    }

    /// Gives the frame back once the host's reads of its texture reach
    /// `consumer`: the session waits for it before it renders into the
    /// texture again, and takes the sync file or GL fence that it names.
    ///
    /// Fails with [`ErrorKind::Unsupported`](mln_style::error::ErrorKind), handing
    /// back the frame and `consumer`, for a kind that the session's
    /// [`consumer_sync_kinds`](super::RenderSessionCapabilities::consumer_sync_kinds)
    /// lacks.
    #[expect(
        clippy::result_large_err,
        reason = "the error hands back the frame and the consumer's sync, so that the caller can release it another way"
    )]
    pub fn release(mut self, consumer: ConsumerSync) -> Result<(), (AcquiredFrame, ConsumerSync, Error)> {
        if !self.accepts(consumer.sync.kind) {
            return Err((self, consumer, Error::unsupported("render backend does not support this gpu sync kind")));
        }
        self.done = true;
        give_back(&self.shared, self.slot(), Some(consumer));
        Ok(())
    }

    /// Gives the frame up without saying when the host's reads end: the
    /// session never renders into its texture again, even when
    /// [`set_ring`](crate::Map::set_ring) gives the ring the texture
    /// again, until a [`release_target`](crate::Map::release_target) of
    /// the ring.
    pub fn discard(mut self) {
        self.done = true;
        give_back(&self.shared, self.slot(), None);
    }
}

impl SessionState {
    fn accepts_views(&self) -> bool {
        !self.views_closed
            && matches!(
                self.lifecycle,
                RenderSessionState::Attaching | RenderSessionState::Attached | RenderSessionState::Detaching
            )
    }
}

/// A view of an acquired frame, which [`AcquiredFrame::view`] opens, until
/// it drops.
pub struct FrameView {
    shared: Arc<SessionShared>,
}

impl std::fmt::Debug for FrameView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrameView").finish_non_exhaustive()
    }
}

impl Drop for FrameView {
    fn drop(&mut self) {
        let release = {
            let mut state = self.shared.state.lock();
            state.views = state.views.saturating_sub(1);
            state.views == 0 && std::mem::take(&mut state.viewed_teardown)
        };
        if release {
            #[cfg(not(target_family = "wasm"))]
            if self.shared.driver == Driver::CoreWorker && !mln_engine::exec::thread::is_library_thread() {
                let (tx, rx) = std::sync::mpsc::sync_channel::<()>(1);
                self.shared.queue.post(move |worker, _| {
                    worker.release_viewed();
                    drop(tx);
                });
                let _ = rx.recv();
                return;
            }
            self.shared.queue.post(|worker, _| worker.release_viewed());
        }
    }
}

impl Drop for AcquiredFrame {
    fn drop(&mut self) {
        if !self.done {
            give_back(&self.shared, self.slot(), Some(ConsumerSync::of(GpuSync::of(SyncKind::CpuComplete))));
        }
    }
}

/// Gives the ring's `slot` back to the session, with the host's `consumer`
/// sync, or discarded without one.
fn give_back(shared: &Arc<SessionShared>, slot: usize, consumer: Option<ConsumerSync>) {
    let mut state = shared.state.lock();
    state.acquired_frames = state.acquired_frames.saturating_sub(1);
    if !state.accepts_views() {
        state.ring.complete_release(slot, consumer.as_ref().map(|consumer| consumer.sync.kind), false);
        // A sync file that no backend waits on closes with `consumer`.
        return;
    }
    let post = if let Some(sync) = consumer {
        let sequence = state.map.as_ref().map_or(0, |map| map.sent_sequence());
        shared.queue.post_deferred(move |worker, turn| worker.release_slot(slot, sync, sequence, turn))
    } else {
        state.ring.mark_discarded(slot);
        shared.queue.post_deferred(move |worker, turn| worker.discard_slot(slot, turn))
    };
    drop(state);
    post.finish();
}
