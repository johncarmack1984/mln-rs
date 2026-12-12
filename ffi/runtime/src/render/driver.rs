//! Service of a render session on the runtime or host thread.

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use mln_style::error::Error;

use super::Driver;
use super::session::{Abandoner, RenderSessionState, SessionShared};
use super::worker::{SessionQueue, Worker};
use crate::runtime::Outbox;

/// A render session's graphics work, owned by its runtime or by the
/// graphics thread of a [`Driver::CallerThread`] host.
///
/// A host takes it with [`Map::take_driver_work`](crate::Map::take_driver_work)
/// and keeps it on that thread, where the renderer and graphics objects
/// live. Call [`service`](Self::service) each time the target's
/// [`driver_work_wake`](crate::AttachOptions::driver_work_wake) runs, until
/// [`is_finished`](Self::is_finished) returns true.
///
/// Dropping it before then abandons the target, as
/// [`Map::abandon_target`](crate::Map::abandon_target) does, and lets
/// go of the graphics objects on this thread.
pub struct DriverWork {
    shared: Arc<SessionShared>,
    /// The session's worker, once the first service built it.
    worker: Cell<Option<Box<Worker>>>,
    finished: Cell<bool>,
}

impl std::fmt::Debug for DriverWork {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DriverWork").field("finished", &self.finished.get()).finish_non_exhaustive()
    }
}

/// What a [`DriverWork::service`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceOutcome {
    /// The service ran the session's work that was ready.
    Ran,
    /// The session ended before the call: its detach or release completed,
    /// or it was abandoned. A service of an abandoned session lets go of its
    /// graphics objects before it reports this.
    Ended,
}

/// Keeps reentrant service and abandon busy through callback delivery.
struct InCall<'a>(&'a SessionShared);

impl Drop for InCall<'_> {
    fn drop(&mut self) {
        self.0.in_call.store(false, Ordering::SeqCst);
    }
}

impl DriverWork {
    pub(crate) fn new(shared: Arc<SessionShared>) -> DriverWork {
        DriverWork { shared, worker: Cell::new(None), finished: Cell::new(false) }
    }

    /// Runs the session's work that is ready, and returns once none is: the
    /// attach, frames, the work that the handle sent, and the detach. The
    /// first service builds the session's renderer: in the browser, the first
    /// once the device that the session asked WebGPU for is there. The
    /// session's completions and other wakes may run inside it, on this
    /// thread, but its driver work wake doesn't: the service takes the work
    /// that comes while it runs. Work that is ready after it runs the wake
    /// again.
    ///
    /// Fails with [`ErrorKind::Busy`](mln_style::error::ErrorKind) inside a service
    /// that is running, which takes the work instead.
    pub fn service(&self) -> Result<ServiceOutcome, Error> {
        self.service_with(SessionQueue::run_one)
    }

    /// The host drains work through its callbacks. A runtime turn runs one
    /// task, publishing the map's reports before its replies and wakes.
    pub(crate) fn service_with(
        &self,
        mut step: impl FnMut(&SessionQueue, &mut Worker),
    ) -> Result<ServiceOutcome, Error> {
        if self.finished.get() {
            return Ok(ServiceOutcome::Ended);
        }
        if self.shared.in_call.swap(true, Ordering::SeqCst) {
            return Err(Error::busy("the render session's driver work is running on this thread"));
        }
        let _call = InCall(&self.shared);
        let armed = &self.shared.driver_armed;
        let state = self.shared.state.lock();
        if state.needs_renderer(self.shared.driver) && self.shared.preparing.load(Ordering::SeqCst) {
            armed.store(true, Ordering::SeqCst);
            return Ok(ServiceOutcome::Ran);
        }
        let lifecycle = state.lifecycle;
        drop(state);
        armed.store(false, Ordering::SeqCst);
        let Some(mut worker) = self.worker.take().or_else(|| Worker::build(&self.shared).map(Box::new)) else {
            self.end();
            return Ok(ServiceOutcome::Ended);
        };
        let queue = &self.shared.queue;
        worker.outbox.send();
        loop {
            step(queue, &mut worker);
            worker.outbox.send();
            if self.shared.driver == Driver::CallerThread && !worker.is_done() && queue.has_pending() {
                continue;
            }
            // A post just before rearming may have skipped its wake.
            armed.store(true, Ordering::SeqCst);
            if worker.is_done() || !queue.has_pending() {
                break;
            }
            if self.shared.driver == Driver::CoreWorker {
                queue.wake();
                break;
            }
            armed.store(false, Ordering::SeqCst);
        }
        let done = worker.is_done();
        self.worker.set(Some(worker));
        if done {
            self.end();
        }
        Ok(if lifecycle == RenderSessionState::Abandoned { ServiceOutcome::Ended } else { ServiceOutcome::Ran })
    }

    pub(crate) fn shut_down(&mut self) -> bool {
        self.worker.get_mut().as_mut().is_some_and(|worker| worker.shut_down())
    }

    /// Whether the session ended, so the host needn't service it again.
    pub fn is_finished(&self) -> bool {
        self.finished.get()
    }

    /// Lets go of the session's renderer and graphics objects, then of the
    /// driver-work wake: its release tells the host that the session makes
    /// no more graphics calls.
    fn end(&self) {
        self.finished.set(true);
        let mut outbox = Outbox::default();
        let gate = self.shared.gate.lock();
        let worker = self.worker.take();
        if let Some(worker) = worker {
            let _ = mln_engine::exec::panic::catch(|| worker.close(&mut outbox));
        }
        drop(gate);
        self.shared.clear_driver_waker();
        outbox.deliver();
        // The session's work that waits, and that comes from now on, drops,
        // so tasks that hold the queue can't keep it alive.
        self.shared.queue.close();
    }
}

impl Drop for DriverWork {
    fn drop(&mut self) {
        if self.finished.get() {
            return;
        }
        if self.shared.driver == Driver::CallerThread {
            let _ = self.shared.abandon(Abandoner::Library, false);
            self.end();
        } else {
            self.end();
            self.shared.runtime_stopped();
        }
    }
}
