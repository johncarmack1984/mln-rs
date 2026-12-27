//! Ring targets: a [`BorrowedTarget`] draws frames into a ring of the host's
//! textures and gives each back, and an [`ExportedTarget`] draws into a ring
//! of images of its own, which it exports, through a borrowed target over
//! each generation of them.
//!
//! A backend implements [`RingTextures`] for the host's textures,
//! [`RingBackend`], which imports them into its `Gpu` and makes the sync with
//! which each side waits for the other, and [`Exporter`], which allocates an
//! exported ring's images. The targets here do the rest: which slot a frame
//! draws into, which of the host's reads it waits for, what a texture that
//! the ring has again keeps across a replacement, and the older generations
//! that a resize leaves to the frames the host holds.

use crate::error::Error;
use crate::export::{ExportKind, ExportedFrame, ExportedRing, Generations};
use crate::frame::{ConsumerSync, FrameImage, FrameTarget, GpuSync, Handoff, ProducerSync, SyncKind};
use crate::gpu::{
    Gpu, GpuError, ResourceId, TargetFormats, TextureDesc, TextureId, TextureUsage, Wait, destroy_unused,
};
use crate::log_target;
use crate::renderer_backend::RendererBackend;
use crate::size::Size;

/// The host's textures of a ring: one color texture for each slot, and
/// either one depth and stencil texture for each slot or none, in which
/// case frames draw into one of the target's own.
pub trait RingTextures {
    /// One of the host's color textures, as the backend's API names it.
    type Image;

    /// The color textures, one for each slot.
    fn images(&self) -> &[Self::Image];

    /// Whether `a` and `b` are the same texture of the host's.
    fn same_image(a: &Self::Image, b: &Self::Image) -> bool;

    /// The size of the textures, in physical pixels.
    fn size(&self) -> Size;

    /// Whether the host gave depth and stencil textures.
    fn has_depth(&self) -> bool;
}

/// A backend's part of a [`BorrowedTarget`]: the objects that its frames
/// signal, and how the host's textures and syncs become textures and waits
/// of its `Gpu`.
pub trait RingBackend: Sized {
    /// The backend's `Gpu`, which the host's textures are imported into.
    type Gpu: Gpu;
    /// The backend that the target is built on.
    type Renderer: RendererBackend<Gpu = Self::Gpu>;
    /// The host's textures.
    type Textures: RingTextures;
    /// What the next frame drawn into a slot waits for: the host's reads of
    /// the slot's texture.
    type Wait;
    /// What a slot's last frame handed the host and the target keeps until
    /// the host gives the slot back, such as a sync file.
    type Handed;

    /// The ring's objects for frames drawn into `textures` on `backend` and
    /// handed to the host with sync of the kind `producer`, once both are
    /// checked: `textures` against the backend's device, and `producer`
    /// against the kinds with which the backend hands frames over.
    fn new(backend: &mut Self::Renderer, textures: &Self::Textures, producer: SyncKind) -> Result<Self, Error>;

    /// Checks that `next`, as many textures as `current`, may replace them:
    /// textures of their formats, with depth textures where they have them,
    /// and as [`new`](Self::new) checks them.
    fn check_replacement(&self, current: &Self::Textures, next: &Self::Textures) -> Result<(), Error>;

    /// The formats that frames draw into `textures` in. Where the host gave
    /// no depth textures, the depth and stencil format is that of the
    /// target's own, which it names.
    fn targets(gpu: &Self::Gpu, textures: &Self::Textures) -> Result<TargetFormats, Error>;

    /// Imports the host's color texture at `slot` into `gpu`, or with
    /// `depth`, its depth and stencil texture.
    fn import(gpu: &mut Self::Gpu, textures: &Self::Textures, slot: usize, depth: bool) -> Result<TextureId, GpuError>;

    /// What the next frame drawn into a slot waits for, once the host gave
    /// the slot back with `consumer`, or `None` when it waits for nothing.
    fn wait_for(&mut self, gpu: &mut Self::Gpu, consumer: ConsumerSync) -> Result<Option<Self::Wait>, Error>;

    /// Has the next submit of `gpu` that draws into `texture` wait for
    /// `wait`.
    fn wait_before_using(gpu: &mut Self::Gpu, texture: TextureId, wait: &Self::Wait) -> Result<(), GpuError> {
        let _ = (gpu, texture, wait);
        Ok(())
    }

    /// Has the next submit of `gpu` wait for what `texture` waits for,
    /// though nothing drew into it.
    fn take_waits_into_next_submit(gpu: &mut Self::Gpu, texture: TextureId) {
        let _ = (gpu, texture);
    }

    /// Drops what `texture` waits for, which no submit of `gpu` takes now.
    /// Returns whether it waited for something, which no pass took: false
    /// where a pass that drew into it took its waits into a submit.
    fn forget_waits(gpu: &mut Self::Gpu, texture: TextureId) -> bool {
        let _ = (gpu, texture);
        false
    }

    /// A submit of `gpu` took `wait`, or may have, which the ring lets go of
    /// once the work submitted so far and the next submit's is done.
    fn waited(gpu: &mut Self::Gpu, wait: Self::Wait) {
        let _ = (gpu, wait);
    }

    /// Prepares the ring's commands for submission, before the target flushes
    /// and signals the producer's sync. `slot` is the slot of the frame
    /// ending, with any pending consumer `wait` for that slot, or `None` when
    /// the target is releasing or replacing its textures. Returning `false`
    /// drops the frame.
    fn prepare_submit(
        &mut self,
        gpu: &mut Self::Gpu,
        textures: &Self::Textures,
        slot: Option<usize>,
        wait: Option<&Self::Wait>,
    ) -> bool {
        let _ = (gpu, textures, slot, wait);
        true
    }

    /// Has the next submit of `gpu` signal the object that the host waits
    /// on for a frame, for a producer kind that names one.
    fn signal_after_next_submit(&mut self, gpu: &mut Self::Gpu) {
        let _ = gpu;
    }

    /// The sync that the host waits for, once the frame was submitted, for
    /// a producer kind that names an object, and what the slot keeps of it
    /// until the host gives it back. `None` when there is none, which drops
    /// the frame. A frame that hands nothing to keep leaves what the slot
    /// kept of an earlier frame until the host gives the slot back.
    fn producer_sync(&mut self, gpu: &mut Self::Gpu) -> Option<(ProducerSync, Option<Self::Handed>)> {
        let _ = gpu;
        None
    }

    /// Releases what a frame or texture release handed the host, with `gpu`,
    /// when the target drops it before its own [`Drop`].
    fn release_handed(gpu: &mut Self::Gpu, handed: Self::Handed) {
        let _ = (gpu, handed);
    }

    /// Lets go of the objects that the frames signal once the work
    /// submitted so far is done, as the target goes.
    fn tear_down(&mut self, gpu: &mut Self::Gpu) {
        let _ = gpu;
    }

    /// Blocks until the work submitted so far is done, where the backend
    /// must before a target dropped without its tear-down, and so without
    /// the `Gpu` to defer to, lets go of what the frames used. Logs `what`
    /// was going on when the wait fails.
    fn wait_for_frames(&self, what: &str) {
        let _ = what;
    }

    /// Lets go of `wait`, which no submit takes.
    fn forget(wait: Self::Wait) {
        let _ = wait;
    }
}

/// A ring's textures as textures of the backend's `Gpu`, with their depth
/// and stencil textures: the host's, or one of the target's own.
pub struct Imports {
    size: Size,
    targets: TargetFormats,
    color: Vec<TextureId>,
    /// The host's depth and stencil textures, one for each slot.
    depth: Vec<TextureId>,
    /// The target's own depth and stencil, when the host gave none.
    own_depth: Option<TextureId>,
}

impl Imports {
    /// Imports `textures` into `gpu`, and makes a depth and stencil texture
    /// of the target's own where the host gave none.
    ///
    /// Fails as [`RingBackend::targets`] does, and with
    /// [`ErrorKind::Failed`](crate::ErrorKind) when `gpu` can't import a
    /// texture or make the depth and stencil texture. What it imported is
    /// then destroyed.
    pub fn new<B: RingBackend>(gpu: &mut B::Gpu, textures: &B::Textures) -> Result<Imports, Error> {
        let mut imports = Imports {
            size: textures.size(),
            targets: B::targets(gpu, textures)?,
            color: Vec::new(),
            depth: Vec::new(),
            own_depth: None,
        };
        match imports.import::<B>(gpu, textures) {
            Ok(()) => Ok(imports),
            Err(error) => {
                imports.tear_down(gpu);
                Err(error)
            }
        }
    }

    fn import<B: RingBackend>(&mut self, gpu: &mut B::Gpu, textures: &B::Textures) -> Result<(), Error> {
        let import = |gpu: &mut B::Gpu, slot, depth| {
            B::import(gpu, textures, slot, depth)
                .map_err(|error| Error::failed(format!("Importing a borrowed texture failed: {error}")))
        };
        let slots = textures.images().len();
        for slot in 0..slots {
            self.color.push(import(gpu, slot, false)?);
        }
        if textures.has_depth() {
            for slot in 0..slots {
                self.depth.push(import(gpu, slot, true)?);
            }
        } else {
            let format = self
                .targets
                .depth_stencil
                .ok_or_else(|| Error::unsupported("the ring names no format of its depth and stencil"))?;
            let desc = TextureDesc {
                label: "BorrowedDepthStencil",
                size: self.size,
                format,
                usage: TextureUsage { sampled: false, render_target: true, copy_src: false, transient: false },
                mipmapped: false,
                sample_count: 1,
            };
            let texture = gpu
                .create_texture(&desc)
                .map_err(|error| Error::failed(format!("Making the depth and stencil texture failed: {error}")))?;
            self.own_depth = Some(texture);
        }
        Ok(())
    }

    /// The textures that a frame drawn into `slot` draws into.
    fn frame_image(&self, slot: usize) -> Option<FrameImage> {
        Some(FrameImage {
            size: self.size,
            color: *self.color.get(slot)?,
            depth_stencil: self.own_depth.or_else(|| self.depth.get(slot).copied()),
            keeps_depth: self.own_depth.is_none(),
            depth_attachable_to_any_color: true,
            targets: self.targets,
        })
    }

    /// Destroys the imports in `gpu`, which keeps what the work submitted
    /// so far uses until it finishes.
    fn tear_down(&mut self, gpu: &mut (impl Gpu + ?Sized)) {
        let textures = self.color.drain(..).chain(self.depth.drain(..)).chain(self.own_depth.take());
        destroy_unused(gpu, textures.map(ResourceId::Texture));
    }
}

/// What the next frame drawn into a slot waits for, and what the slot's
/// last frame handed the host.
struct Slot<B: RingBackend> {
    wait: Option<B::Wait>,
    /// The texture that has the next submit that draws into it wait for
    /// `wait`, from the frame begun on the slot until it ends.
    attached: Option<TextureId>,
    /// The producer sync of the slot's last frame, keeping any OS handle it
    /// owns open until the host gives the slot back.
    sync: Option<ProducerSync>,
    handed: Option<B::Handed>,
}

impl<B: RingBackend> Slot<B> {
    fn new(wait: Option<B::Wait>) -> Self {
        Slot { wait, attached: None, sync: None, handed: None }
    }

    /// Lets go of what the slot waits for, and of what the slot handed the
    /// host: at once, unless a pass of a frame begun on the slot took the
    /// wait into a submit, which the wait then outlives.
    fn forget(&mut self, gpu: &mut B::Gpu) {
        let taken = self.detach(gpu);
        if let Some(wait) = self.wait.take() {
            if taken { B::waited(gpu, wait) } else { B::forget(wait) }
        }
        self.sync = None;
        if let Some(handed) = self.handed.take() {
            B::release_handed(gpu, handed);
        }
    }

    /// Ends the frame begun on the slot, if any, without a submit of its
    /// own. Returns whether a pass that drew took the slot's wait into a
    /// submit; otherwise the wait is the next frame's still.
    fn detach(&mut self, gpu: &mut B::Gpu) -> bool {
        self.attached.take().is_some_and(|texture| !B::forget_waits(gpu, texture))
    }
}

/// Frames drawn into the host's textures, each given back to the host.
pub struct BorrowedTarget<B: RingBackend> {
    /// `None` once the target let go of them.
    textures: Option<B::Textures>,
    imports: Imports,
    /// The slot the next frame draws into.
    selected: usize,
    slots: Vec<Slot<B>>,
    producer: SyncKind,
    /// The sync of the last release or replacement of the textures, keeping
    /// any OS handle it owns open until the next one or the target goes.
    released_sync: Option<ProducerSync>,
    /// What the sync of the last release or replacement of the textures
    /// handed the host, until the next one or the target goes.
    handed: Option<B::Handed>,
    /// Whether a tear-down deferred the release of what the frames use,
    /// after which dropping the target needs no wait.
    torn_down: bool,
    ring: B,
}

impl<B: RingBackend> BorrowedTarget<B> {
    /// A target on `backend` that draws into `textures` and hands each frame
    /// to the host with sync of the kind `producer`.
    ///
    /// Fails as [`RingBackend::new`] and [`Imports::new`] do.
    pub fn new(backend: &mut B::Renderer, textures: B::Textures, producer: SyncKind) -> Result<Self, Error> {
        let ring = B::new(backend, &textures, producer)?;
        let imports = Imports::new::<B>(&mut backend.gpu(), &textures)?;
        let slots = textures.images().iter().map(|_| Slot::new(None)).collect();
        Ok(BorrowedTarget {
            textures: Some(textures),
            imports,
            selected: 0,
            slots,
            producer,
            released_sync: None,
            handed: None,
            torn_down: false,
            ring,
        })
    }

    /// Has the next frame draw into the texture at `slot`.
    pub fn select(&mut self, slot: usize) {
        self.selected = slot;
    }

    /// The size of the textures that frames draw into, or drew into last.
    #[must_use]
    pub fn size(&self) -> Size {
        self.imports.size
    }

    /// The host gave the texture at `slot` back: the next frame drawn into
    /// it waits for `consumer`, and the target lets go of what the slot's
    /// last frame handed over.
    ///
    /// Fails with [`ErrorKind::InvalidArgument`](crate::ErrorKind) for a
    /// slot the ring doesn't have, and as [`RingBackend::wait_for`] does,
    /// after which the next frame drawn into the slot waits for nothing.
    pub fn release(&mut self, gpu: &mut B::Gpu, slot: usize, consumer: ConsumerSync) -> Result<(), Error> {
        let Some(state) = self.slots.get_mut(slot) else {
            return Err(Error::invalid_argument("the ring has no such slot"));
        };
        state.forget(gpu);
        state.wait = self.ring.wait_for(gpu, consumer)?;
        Ok(())
    }

    /// The host gave up the texture at `slot` without saying when its reads
    /// end: the target lets go of what the slot's last frame handed over,
    /// and never draws into the texture again.
    pub fn discard(&mut self, gpu: &mut B::Gpu, slot: usize) {
        if let Some(state) = self.slots.get_mut(slot) {
            state.forget(gpu);
        }
    }

    /// Draws into `textures` from now on, which must be as many, and which
    /// the backend checks as [`RingBackend::check_replacement`] does. A
    /// texture that the new ring has again keeps what its next frame waits
    /// for. Returns the sync after which the host may use the textures that
    /// the ring let go of, as [`release_textures`](Self::release_textures)
    /// does.
    ///
    /// Fails with [`ErrorKind::InvalidArgument`](crate::ErrorKind) for
    /// another number of textures, with
    /// [`ErrorKind::InvalidState`](crate::ErrorKind) once the target let
    /// go of its textures, as the check and [`Imports::new`] do, and as
    /// [`release_textures`](Self::release_textures) does. The target then
    /// keeps its textures.
    pub fn replace(&mut self, gpu: &mut B::Gpu, textures: B::Textures) -> Result<GpuSync, Error> {
        let Some(current) = &self.textures else {
            return Err(Error::invalid_state("the ring let go of its textures"));
        };
        if textures.images().len() != current.images().len() {
            return Err(Error::invalid_argument("a ring keeps its depth"));
        }
        self.ring.check_replacement(current, &textures)?;
        let mut imports = Imports::new::<B>(gpu, &textures)?;
        let kept: Vec<Option<usize>> = current
            .images()
            .iter()
            .map(|old| textures.images().iter().position(|image| B::Textures::same_image(old, image)))
            .collect();
        // A texture that the new ring has again keeps its wait for its
        // next frame, unless a pass of the frame begun on it took it.
        for (slot, _) in self.slots.iter_mut().zip(&kept).filter(|(_, kept)| kept.is_some()) {
            if slot.detach(gpu)
                && let Some(wait) = slot.wait.take()
            {
                B::waited(gpu, wait);
            }
        }
        let sync = match self.end_work(gpu) {
            Ok(sync) => sync,
            Err(error) => {
                imports.tear_down(gpu);
                return Err(error);
            }
        };
        std::mem::replace(&mut self.imports, imports).tear_down(gpu);
        let mut slots: Vec<Slot<B>> = textures.images().iter().map(|_| Slot::new(None)).collect();
        for (mut slot, kept) in std::mem::take(&mut self.slots).into_iter().zip(kept) {
            match kept.and_then(|index| slots.get_mut(index)) {
                Some(next) => {
                    next.wait = slot.wait.take();
                    if let Some(handed) = slot.handed.take() {
                        B::release_handed(gpu, handed);
                    }
                }
                None => slot.forget(gpu),
            }
        }
        self.slots = slots;
        self.textures = Some(textures);
        Ok(sync)
    }

    /// Lets go of the textures, and returns the sync after which the host
    /// may use them: the target's GPU work on them, and its waits for the
    /// host, end there. The target keeps the objects that the sync names
    /// until its next release or replacement of textures, or until it goes,
    /// and draws no frame until then.
    ///
    /// Fails with [`ErrorKind::InvalidState`](crate::ErrorKind) once the
    /// target let go of its textures, and with
    /// [`ErrorKind::Failed`](crate::ErrorKind) when it can't submit the
    /// work or make the sync. It keeps its textures then.
    pub fn release_textures(&mut self, gpu: &mut B::Gpu) -> Result<GpuSync, Error> {
        if self.textures.is_none() {
            return Err(Error::invalid_state("the ring let go of its textures"));
        }
        let sync = self.end_work(gpu)?;
        for mut slot in std::mem::take(&mut self.slots) {
            slot.forget(gpu);
        }
        self.imports.tear_down(gpu);
        self.textures = None;
        Ok(sync)
    }

    /// Submits the work recorded so far, with a signal of the producer's
    /// sync after it, and returns that sync, which ends the work on the
    /// textures. A frame begun and not ended lets go of what its slot waits
    /// for: a pass that drew took the wait into the submit, which the wait
    /// outlives, and a frame that drew nothing waits for no host.
    fn end_work(&mut self, gpu: &mut B::Gpu) -> Result<GpuSync, Error> {
        for slot in self.slots.iter_mut().filter(|slot| slot.attached.is_some()) {
            slot.forget(gpu);
        }
        if let Some(textures) = &self.textures {
            let _ = self.ring.prepare_submit(gpu, textures, None, None);
        }
        self.ring.signal_after_next_submit(gpu);
        let wait = if self.producer == SyncKind::CpuComplete { Wait::UntilDone } else { Wait::No };
        gpu.flush(wait).map_err(|error| Error::failed(format!("Submitting a ring's frames failed: {error}")))?;
        let (produced, handed) =
            self.producer_sync(gpu).ok_or_else(|| Error::failed("Making the sync of a ring's frames failed"))?;
        let raw = produced.gpu_sync();
        self.released_sync = Some(produced);
        if let Some(old) = std::mem::replace(&mut self.handed, handed) {
            B::release_handed(gpu, old);
        }
        Ok(raw)
    }

    /// The sync that the host waits for, once the frame was submitted, and
    /// what the slot keeps of it.
    fn producer_sync(&mut self, gpu: &mut B::Gpu) -> Option<(ProducerSync, Option<B::Handed>)> {
        match self.producer {
            SyncKind::QueueOrder => Some((ProducerSync::queue_order(), None)),
            SyncKind::CpuComplete => Some((ProducerSync::cpu_complete(), None)),
            _ => self.ring.producer_sync(gpu),
        }
    }
}

impl<B: RingBackend> FrameTarget for BorrowedTarget<B> {
    type Gpu = B::Gpu;

    /// The selected slot's texture, which the frame's first submit that
    /// draws into it waits for the host's reads before.
    fn begin_frame(&mut self, gpu: &mut B::Gpu) -> Option<FrameImage> {
        let image = self.imports.frame_image(self.selected)?;
        // A frame begun again keeps the wait it attached.
        if let Some(state) = self.slots.get_mut(self.selected)
            && state.attached != Some(image.color)
            && let Some(wait) = &state.wait
        {
            if let Err(error) = B::wait_before_using(gpu, image.color, wait) {
                tracing::error!(target: log_target::RENDER, error = %error, "Waiting for the host's reads failed");
            }
            state.attached = Some(image.color);
        }
        Some(image)
    }

    /// Submits what is left of the frame, signaling the producer's sync
    /// after it.
    fn end_frame(&mut self, gpu: &mut B::Gpu) -> Result<Handoff, Error> {
        let slot = self.selected;
        let Some(color) = self.imports.color.get(slot).copied() else {
            return Ok(Handoff::Dropped);
        };
        let wait = self.slots.get(slot).and_then(|state| state.wait.as_ref());
        if let Some(textures) = &self.textures
            && !self.ring.prepare_submit(gpu, textures, Some(slot), wait)
        {
            return Err(Error::failed("Preparing a ring's frame for submission failed"));
        }
        // What no pass took yet, such as where the frame drew nothing.
        B::take_waits_into_next_submit(gpu, color);
        self.ring.signal_after_next_submit(gpu);
        let wait = if self.producer == SyncKind::CpuComplete { Wait::UntilDone } else { Wait::No };
        let submitted = gpu.flush(wait);
        // The frame's submits took what the slot waited for.
        if let Some(state) = self.slots.get_mut(slot)
            && state.attached.take() == Some(color)
            && let Some(wait) = state.wait.take()
        {
            B::waited(gpu, wait);
        }
        if let Err(error) = submitted {
            tracing::error!(target: log_target::RENDER, error = %error, "Submitting a borrowed texture's frame failed");
            return Err(Error::failed(format!("Submitting a borrowed texture's frame failed: {error}")));
        }
        let Some((produced, handed)) = self.producer_sync(gpu) else {
            return Err(Error::failed("Making the sync of a ring's frame failed"));
        };
        if let Some(state) = self.slots.get_mut(slot) {
            state.sync = Some(produced.clone());
            if let Some(handed) = handed
                && let Some(old) = state.handed.replace(handed)
            {
                B::release_handed(gpu, old);
            }
        }
        Ok(Handoff::GivenBack { slot, sync: produced })
    }

    /// Lets go of what the slots wait for, submits the work recorded so
    /// far, and destroys the imports and the ring's objects once the frames
    /// drawn so far are done, without blocking.
    fn tear_down(&mut self, gpu: &mut B::Gpu) {
        for mut slot in std::mem::take(&mut self.slots) {
            slot.forget(gpu);
        }
        self.released_sync = None;
        if let Some(handed) = self.handed.take() {
            B::release_handed(gpu, handed);
        }
        if let Err(error) = gpu.flush(Wait::No) {
            tracing::error!(
                target: log_target::RENDER,
                error = %error, "Submitting the frames before a borrowed target's deletion failed"
            );
        }
        self.imports.tear_down(gpu);
        self.ring.tear_down(gpu);
        self.torn_down = true;
    }
}

impl<B: RingBackend> Drop for BorrowedTarget<B> {
    /// Lets go of what the slots wait for, after the frames drawn so far
    /// where the backend must wait and no tear-down deferred it. The wait of a
    /// frame begun and not ended drops without [`RingBackend::forget`],
    /// which leaks what the backend made for it: a submit to come may have
    /// taken it, and without the `Gpu` nothing defers its release past that
    /// submit.
    fn drop(&mut self) {
        if !self.torn_down {
            self.ring.wait_for_frames("borrowed target deletion");
        }
        for slot in self.slots.drain(..) {
            if slot.attached.is_none()
                && let Some(wait) = slot.wait
            {
                B::forget(wait);
            }
        }
    }
}

/// A backend's part of an [`ExportedTarget`]: the images that it allocates
/// and exports, and the host's textures over them, which a
/// [`BorrowedTarget`] draws into.
pub trait Exporter: Sized {
    /// The backend's part of the borrowed target over a generation's images.
    type Ring: RingBackend;
    /// One generation's images, which go after the target that draws into
    /// them.
    type Images;

    /// What allocates the images of `ring`, which the backend shares in
    /// `kind` and hands over with sync of the kind `producer`.
    ///
    /// Fails with [`ErrorKind::Unsupported`](crate::ErrorKind) when the
    /// backend can't export `kind` or hand frames over with `producer`.
    fn new(
        backend: &mut <Self::Ring as RingBackend>::Renderer,
        ring: &ExportedRing,
        kind: ExportKind,
        producer: SyncKind,
    ) -> Result<Self, Error>;

    /// A generation of images of `size` pixels, and the textures over them
    /// that frames draw into.
    fn allocate(
        &self,
        backend: &mut <Self::Ring as RingBackend>::Renderer,
        size: Size,
    ) -> Result<(Self::Images, <Self::Ring as RingBackend>::Textures), Error>;

    /// Lets go of `images`, which `gpu`'s frames drew into, once the work
    /// submitted so far is done.
    fn release_images(gpu: &mut <Self::Ring as RingBackend>::Gpu, images: Self::Images) {
        let _ = gpu;
        drop(images);
    }

    /// The frame at `slot` of a generation of `images`, whose textures are
    /// `textures`.
    fn frame(
        &self,
        images: &Self::Images,
        textures: &<Self::Ring as RingBackend>::Textures,
        slot: usize,
    ) -> Option<ExportedFrame>;
}

/// One generation of an exported ring's images, of one size, and the
/// borrowed target that draws into them.
struct Generation<E: Exporter> {
    // Before the images: dropping it without a tear-down waits, where the
    // backend must, for the frames that drew into them.
    target: BorrowedTarget<E::Ring>,
    /// The images, until a tear-down hands them to the exporter.
    images: Option<E::Images>,
}

impl<E: Exporter> Generation<E> {
    fn new(
        exporter: &E,
        backend: &mut <E::Ring as RingBackend>::Renderer,
        size: Size,
        producer: SyncKind,
    ) -> Result<Self, Error> {
        let (images, textures) = exporter.allocate(backend, size)?;
        match BorrowedTarget::new(backend, textures, producer) {
            Ok(target) => Ok(Generation { target, images: Some(images) }),
            Err(error) => {
                E::release_images(&mut backend.gpu(), images);
                Err(error)
            }
        }
    }

    /// Tears the target down, and lets the exporter release the images
    /// once the frames that drew into them are done.
    fn tear_down(&mut self, gpu: &mut <E::Ring as RingBackend>::Gpu) {
        self.target.tear_down(gpu);
        if let Some(images) = self.images.take() {
            E::release_images(gpu, images);
        }
    }
}

/// Frames drawn into images of the target's own, which it exports, and
/// queued for the host to acquire.
pub struct ExportedTarget<E: Exporter> {
    exporter: E,
    producer: SyncKind,
    generations: Generations<Generation<E>>,
}

impl<E: Exporter> ExportedTarget<E> {
    /// A target on `backend` that draws into `ring.depth` images of `size`
    /// pixels, exported as `kind`, and hands each frame over with sync of
    /// the kind `producer`.
    ///
    /// Fails as [`Exporter::new`], [`Exporter::allocate`] and
    /// [`BorrowedTarget::new`] do.
    pub fn new(
        backend: &mut <E::Ring as RingBackend>::Renderer,
        ring: &ExportedRing,
        kind: ExportKind,
        size: Size,
        producer: SyncKind,
    ) -> Result<Self, Error> {
        let exporter = E::new(backend, ring, kind, producer)?;
        let current = Generation::new(&exporter, backend, size, producer)?;
        Ok(ExportedTarget { exporter, producer, generations: Generations::new(current) })
    }

    /// Has the next frame draw into the image at `slot`.
    pub fn select(&mut self, slot: usize) {
        if let Some(current) = self.generations.current_mut() {
            current.target.select(slot);
        }
    }

    /// The host gave the frame at `slot` back, once its reads reach
    /// `consumer`. A frame of an older generation lets go of its image,
    /// which no frame draws into again.
    ///
    /// Fails as [`BorrowedTarget::release`] does.
    pub fn release(
        &mut self,
        gpu: &mut <E::Ring as RingBackend>::Gpu,
        slot: usize,
        consumer: ConsumerSync,
    ) -> Result<(), Error> {
        if self.generations.give_back(slot, |mut generation| generation.tear_down(gpu)) {
            return Ok(());
        }
        match self.generations.current_mut() {
            Some(current) => current.target.release(gpu, slot, consumer),
            None => Ok(()),
        }
    }

    /// The host gave the frame at `slot` up without saying when its reads
    /// end.
    pub fn discard(&mut self, gpu: &mut <E::Ring as RingBackend>::Gpu, slot: usize) {
        if !self.generations.give_back(slot, |mut generation| generation.tear_down(gpu))
            && let Some(current) = self.generations.current_mut()
        {
            current.target.discard(gpu, slot);
        }
    }

    /// Draws into images of `size` pixels from now on. The frames that the
    /// host holds, at `held` slots, keep their images. Returns whether the
    /// ring has new images, which it doesn't when they have `size` already.
    ///
    /// Fails as [`new`](Self::new) does, and the target then keeps its own
    /// images.
    pub fn resize(
        &mut self,
        backend: &mut <E::Ring as RingBackend>::Renderer,
        size: Size,
        held: &[usize],
    ) -> Result<bool, Error> {
        if self.size() == Some(size) {
            return Ok(false);
        }
        self.renew(backend, size, held)?;
        Ok(true)
    }

    /// Draws into new images of `size` pixels from now on, also when it has
    /// images of that size or none. The frames that the host holds, at
    /// `held` slots, keep their images.
    ///
    /// Fails as [`new`](Self::new) does, and the target then keeps the
    /// images it had.
    pub fn renew(
        &mut self,
        backend: &mut <E::Ring as RingBackend>::Renderer,
        size: Size,
        held: &[usize],
    ) -> Result<(), Error> {
        let next = Generation::new(&self.exporter, backend, size, self.producer)?;
        let mut gpu = backend.gpu();
        self.generations.replace(next, held, |mut generation| generation.tear_down(&mut gpu));
        Ok(())
    }

    /// Lets go of the images that frames draw into, which the host holds no
    /// frame of, and frees them before it returns. Frames draw into none
    /// until [`renew`](Self::renew).
    pub fn release_images(&mut self, gpu: &mut <E::Ring as RingBackend>::Gpu) {
        self.generations.take_current(|mut generation| generation.tear_down(gpu));
        // A backend that frees images once a later submit finishes would
        // keep them until the next frame, which a released target doesn't
        // draw: a waited flush frees them now.
        if let Err(error) = gpu.flush(Wait::UntilDone) {
            tracing::error!(target: log_target::RENDER, error = %error, "Freeing an exported ring's images failed");
        }
    }

    /// The size of the images that frames draw into, or `None` once the
    /// target let go of them.
    #[must_use]
    pub fn size(&self) -> Option<Size> {
        self.generations.current().map(|current| current.target.size())
    }

    /// The images of the frame at `slot`: of the generation that the host
    /// holds it in.
    #[must_use]
    pub fn image(&self, slot: usize) -> Option<ExportedFrame> {
        let generations = &self.generations;
        let generation = generations.retired(slot).or(generations.current())?;
        self.exporter.frame(generation.images.as_ref()?, generation.target.textures.as_ref()?, slot)
    }
}

impl<E: Exporter> FrameTarget for ExportedTarget<E> {
    type Gpu = <E::Ring as RingBackend>::Gpu;

    fn begin_frame(&mut self, gpu: &mut Self::Gpu) -> Option<FrameImage> {
        self.generations.current_mut()?.target.begin_frame(gpu)
    }

    fn end_frame(&mut self, gpu: &mut Self::Gpu) -> Result<Handoff, Error> {
        let Some(current) = self.generations.current_mut() else { return Ok(Handoff::Dropped) };
        current.target.end_frame(gpu).map(|handoff| match handoff {
            Handoff::GivenBack { slot, sync } => Handoff::Queued { slot, sync },
            other => other,
        })
    }

    fn tear_down(&mut self, gpu: &mut Self::Gpu) {
        self.generations.clear(|generation| generation.tear_down(gpu));
    }
}

#[cfg(test)]
#[path = "ring_test.rs"]
mod tests;
