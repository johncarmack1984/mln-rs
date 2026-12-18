//! The result of work that a backend hands its caller to run on another
//! thread ahead of the call that needs it ([`Gpu::prepare_shader`]), such as
//! a shader's compile: [`Prepared`] is the backend's half, which the call
//! takes the result from, and [`CompileJob`] the caller's, which runs the
//! work.
//!
//! The call never waits for a job that hasn't started: it claims the work,
//! which the job then skips, and does it on its own thread. It waits only
//! for a job that is running, which ends. A job that the caller drops
//! unrun, or one whose work panics, leaves the work to the call.
//!
//! [`Gpu::prepare_shader`]: crate::gpu::Gpu::prepare_shader

#[cfg(not(panic = "abort"))]
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use parking_lot::{Condvar, Mutex};

use crate::gpu::CompileJob;
#[cfg(not(panic = "abort"))]
use crate::log_target;

/// Where a [`Prepared`]'s work stands.
enum State<T> {
    /// Its job hasn't started.
    Queued,
    Running,
    Done(T),
    /// Its result was taken, its work claimed before its job started, or
    /// its job's work panicked: the job does nothing, and a take finds no
    /// result.
    Gone,
}

struct Slot<T> {
    state: Mutex<State<T>>,
    done: Condvar,
}

/// The result of work that a [`CompileJob`] does on another thread, which
/// [`take`](Self::take) waits for while the job runs. Dropping it skips the
/// job if it hasn't started.
pub struct Prepared<T> {
    slot: Option<Arc<Slot<T>>>,
}

impl<T: Send + 'static> Prepared<T> {
    /// The result of `work`, and the job that does it.
    pub fn new(work: impl FnOnce() -> T + Send + 'static) -> (Prepared<T>, CompileJob) {
        let slot = Arc::new(Slot { state: Mutex::new(State::Queued), done: Condvar::new() });
        let job_slot = Arc::clone(&slot);
        let job: CompileJob = Box::new(move || {
            {
                let mut state = job_slot.state.lock();
                if !matches!(*state, State::Queued) {
                    return;
                }
                *state = State::Running;
            }
            #[cfg(panic = "abort")]
            let next = State::Done(work());
            #[cfg(not(panic = "abort"))]
            let next = if let Ok(value) = catch_unwind(AssertUnwindSafe(work)) {
                State::Done(value)
            } else {
                tracing::error!(
                    target: log_target::RENDER,
                    "Work prepared for a GPU call panicked; the call does it"
                );
                State::Gone
            };
            *job_slot.state.lock() = next;
            job_slot.done.notify_all();
        });
        (Prepared { slot: Some(slot) }, job)
    }
}

impl<T> Prepared<T> {
    /// The result of the work: once the job is done, waiting for it while
    /// it runs. `None` where the job hasn't started, which it then skips,
    /// or its work panicked: the caller does the work itself.
    pub fn take(mut self) -> Option<T> {
        let slot = self.slot.take()?;
        let mut state = slot.state.lock();
        while matches!(*state, State::Running) {
            slot.done.wait(&mut state);
        }
        match std::mem::replace(&mut *state, State::Gone) {
            State::Done(result) => Some(result),
            State::Queued | State::Running | State::Gone => None,
        }
    }
}

impl<T> Drop for Prepared<T> {
    fn drop(&mut self) {
        if let Some(slot) = &self.slot {
            let mut state = slot.state.lock();
            if matches!(*state, State::Queued) {
                *state = State::Gone;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use super::*;

    #[test]
    fn a_take_after_the_job_returns_its_result() {
        let (prepared, job) = Prepared::new(|| 7);
        job();
        assert_eq!(prepared.take(), Some(7));
    }

    #[test]
    fn a_take_before_the_job_starts_claims_the_work() {
        let (ran_tx, ran_rx) = mpsc::channel();
        let (prepared, job) = Prepared::new(move || ran_tx.send(()).is_ok());
        assert_eq!(prepared.take(), None);
        job();
        assert!(ran_rx.try_recv().is_err(), "the job ran claimed work");
    }

    #[test]
    fn a_take_waits_for_a_running_job() {
        let (started_tx, started_rx) = mpsc::channel();
        let (finish_tx, finish_rx) = mpsc::channel::<()>();
        let (prepared, job) = Prepared::new(move || {
            let _ = started_tx.send(());
            let _ = finish_rx.recv();
            3
        });
        let worker = std::thread::spawn(job);
        started_rx.recv().unwrap();
        let taker = std::thread::spawn(move || prepared.take());
        finish_tx.send(()).unwrap();
        assert_eq!(taker.join().unwrap(), Some(3));
        worker.join().unwrap();
    }

    #[cfg(not(panic = "abort"))]
    #[test]
    fn work_that_panics_leaves_the_work_to_the_take() {
        let (prepared, job) = Prepared::<u32>::new(|| panic!("the work failed"));
        job();
        assert_eq!(prepared.take(), None);
    }

    #[test]
    fn a_dropped_result_skips_its_job() {
        let (ran_tx, ran_rx) = mpsc::channel();
        let (prepared, job) = Prepared::new(move || ran_tx.send(()).is_ok());
        drop(prepared);
        job();
        assert!(ran_rx.try_recv().is_err(), "the job ran work no one takes");
    }
}
