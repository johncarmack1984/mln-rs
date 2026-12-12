//! The graphics work of a render session that the host's thread runs.

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use mln_style::error::Error;

use super::session::{Abandoner, RenderSessionState, SessionShared};
use super::worker::{self, Worker};
use crate::runtime::Outbox;

/// The graphics work of a render session that attached with
/// [`Driver::CallerThread`](crate::Driver::CallerThread), which runs only
/// when the host's graphics thread calls [`service`](Self::service).
///
/// It stays on the thread that took it from
/// [`Map::take_driver_work`](crate::Map::take_driver_work),
/// where the target's renderer and graphics objects live. Service it each
/// time the target's
/// [`driver_work_wake`](crate::AttachOptions::driver_work_wake) runs, until
/// it [`is_finished`](Self::is_finished).
///
/// Dropping it before then abandons the target, as
/// [`Map::abandon_target`](crate::Map::abandon_target) does, and lets
/// go of the graphics objects on this thread.
pub struct DriverWork {
    shared: Arc<SessionShared>,
    /// The session's worker, once the first service built it.
    worker: Cell<Option<Worker>>,
    servicing: Cell<bool>,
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

impl DriverWork {
    pub(crate) fn new(shared: Arc<SessionShared>) -> DriverWork {
        DriverWork { shared, worker: Cell::new(None), servicing: Cell::new(false), finished: Cell::new(false) }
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
        if self.finished.get() {
            return Ok(ServiceOutcome::Ended);
        }
        if self.servicing.replace(true) {
            return Err(Error::busy("the render session's driver work is running on this thread"));
        }
        let abandoned = self.shared.state.lock().lifecycle == RenderSessionState::Abandoned;
        let armed = &self.shared.driver_armed;
        if !abandoned && self.shared.preparing.load(Ordering::SeqCst) {
            armed.store(true, Ordering::SeqCst);
            // The session's device is on its way, and the wake runs once it
            // is here.
            self.servicing.set(false);
            return Ok(ServiceOutcome::Ran);
        }
        let Some(queue) = self.shared.caller_queue() else {
            self.servicing.set(false);
            return Ok(ServiceOutcome::Ended);
        };
        {
            let _call = self.shared.enter_call();
            // The wake waits while the service runs, and the service runs
            // the work that comes meanwhile, so the wake never comes on this
            // thread during a service. It's armed again only once the queue
            // is empty; work that came just before that runs here too.
            armed.store(false, Ordering::SeqCst);
            let mut worker = self.worker.take();
            worker::build_caller(&self.shared, &mut worker);
            loop {
                while queue.run_once(&mut worker) {}
                armed.store(true, Ordering::SeqCst);
                if !queue.has_pending() {
                    break;
                }
                armed.store(false, Ordering::SeqCst);
            }
            let done = worker.as_ref().is_some_and(Worker::is_done);
            self.worker.set(worker);
            if abandoned || done {
                self.end();
            }
        }
        self.servicing.set(false);
        Ok(if abandoned { ServiceOutcome::Ended } else { ServiceOutcome::Ran })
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
            worker.close(&mut outbox);
        }
        drop(gate);
        self.shared.clear_driver_waker();
        outbox.deliver();
        // The session's work that waits, and that comes from now on, drops,
        // so tasks that hold the queue can't keep it alive.
        if let Some(queue) = self.shared.caller_queue() {
            queue.close();
        }
    }
}

impl Drop for DriverWork {
    fn drop(&mut self) {
        if self.finished.get() {
            return;
        }
        let _ = self.shared.abandon(Abandoner::Library, false);
        self.end();
    }
}
