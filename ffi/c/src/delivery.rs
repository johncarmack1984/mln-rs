//! `delivery.h`: queues that hold callback calls until the host dispatches
//! them on a thread it chooses.
//!
//! Calls run in push order. A queue wakes its host when it goes from empty to
//! nonempty, and a dispatch takes every call queued by then, so a host that
//! dispatches after each wake misses none. Registrations hold their queue, so
//! a released queue lives on, closed, until the last of them goes. Closing
//! drops queued calls and refuses new ones. Each call owns its cleanup.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mln_style::error::ErrorKind;
use parking_lot::Mutex;

use crate::callback::Wake;
use crate::error::Error;
use crate::generated::types::{
    mln_delivery_queue, mln_delivery_queue_options, mln_diagnostic, mln_status, mln_user_data_release, mln_wake,
};
use crate::handles::{self, HandleKind, HandleTable};
use crate::{abi, process_exit};

type Call = Box<dyn FnOnce() + Send>;

pub(crate) struct Queue {
    state: Mutex<State>,
    pub(crate) abandon: mln_user_data_release,
    // Set while a dispatch runs calls. A dispatch that finds one running sets
    // `dispatch_requested`, which makes the running one take the calls again.
    dispatching: AtomicBool,
    dispatch_requested: AtomicBool,
}

#[derive(Default)]
struct State {
    pending: VecDeque<Call>,
    /// The calls that the running dispatch took and hasn't run yet, which a
    /// release from inside one of them abandons.
    running: VecDeque<Call>,
    closed: bool,
    wake: Option<Arc<Wake>>,
}

impl Queue {
    fn new(wake: Option<Arc<Wake>>, abandon: mln_user_data_release) -> Self {
        Self {
            state: Mutex::new(State { wake, ..State::default() }),
            abandon,
            dispatching: AtomicBool::new(false),
            dispatch_requested: AtomicBool::new(false),
        }
    }

    /// Queues a call, or drops it and returns false when the queue is closed.
    pub(crate) fn push(&self, call: impl FnOnce() + Send + 'static) -> bool {
        let call = Box::new(call);
        let wake = {
            let mut state = self.state.lock();
            if state.closed {
                return false;
            }
            let was_empty = state.pending.is_empty();
            state.pending.push_back(call);
            // The clone keeps the wake alive across the call, even when the
            // host releases the queue from inside it.
            if was_empty { state.wake.clone() } else { None }
        };
        if let Some(wake) = wake {
            wake.notify();
        }
        true
    }

    /// Runs the queued calls on this thread, in push order. Returns false
    /// when another dispatch is running, which then runs them instead.
    pub(crate) fn dispatch(&self) -> bool {
        self.dispatch_requested.store(true, Ordering::Release);
        let mut acquired = false;
        while !self.dispatching.swap(true, Ordering::AcqRel) {
            acquired = true;
            while self.dispatch_requested.swap(false, Ordering::AcqRel) {
                self.run_calls();
            }
            // A swap rather than a store, so that a dispatch that saw this one
            // running has its request visible to the check after it.
            self.dispatching.swap(false, Ordering::AcqRel);
            if !self.dispatch_requested.load(Ordering::Acquire) {
                break;
            }
        }
        acquired
    }

    /// Runs the queued calls, until the process begins to exit.
    fn run_calls(&self) {
        {
            let mut state = self.state.lock();
            if state.closed || process_exit::exiting() {
                return;
            }
            let State { pending, running, .. } = &mut *state;
            running.append(pending);
        }
        loop {
            let call = {
                let mut state = self.state.lock();
                if state.closed || process_exit::exiting() {
                    return;
                }
                match state.running.pop_front() {
                    Some(call) => call,
                    None => return,
                }
            };
            call();
        }
    }

    /// Drop calls outside the lock. Their cleanup may call back into the library.
    fn close(&self) {
        let mut state = self.state.lock();
        let closed = core::mem::replace(&mut *state, State { closed: true, ..State::default() });
        drop(state);
        if let Some(wake) = closed.wake {
            wake.close();
        }
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        self.close();
    }
}

static QUEUES: HandleTable<Queue> = HandleTable::new(HandleKind::DeliveryQueue);

/// The queue that a registration's `queue` member names.
pub(crate) fn resolve(queue: mln_delivery_queue) -> Result<Arc<Queue>, Error> {
    QUEUES.get(queue)
}

/// `mln_delivery_queue_create()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_delivery_queue_create(
    options: *const mln_delivery_queue_options,
    out_queue: *mut mln_delivery_queue,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        let options = if options.is_null() {
            mln_delivery_queue_options {
                size: size_of::<mln_delivery_queue_options>() as u32,
                wake: mln_wake {
                    callback: None,
                    user_data: core::ptr::null_mut(),
                    release_user_data: None,
                    queue: handles::NULL,
                },
                release_abandoned_user_data: None,
            }
        } else {
            // SAFETY: the caller's contract.
            unsafe { abi::read_sized(options) }?
        };
        if options.wake.queue != handles::NULL {
            return Err(Error::invalid_argument("a delivery queue's own wake must not name a queue"));
        }
        let wake = Arc::new(Wake::new(&options.wake)?);
        // SAFETY: the caller's contract.
        let out_queue = unsafe { handles::out_handle(out_queue, "out_queue") }?;
        let queue = Arc::new(Queue::new(Some(Arc::clone(&wake)), options.release_abandoned_user_data));
        *out_queue = QUEUES.insert(queue)?;
        wake.accept();
        Ok(())
    })
}

/// Disposes of `queue`, as `mln_handle_dispose()` does.
pub(crate) fn dispose(queue: mln_delivery_queue) -> Result<(), Error> {
    if let Some(queue) = QUEUES.retire(queue)? {
        queue.close();
    }
    Ok(())
}

/// `mln_delivery_queue_dispatch()`.
///
/// # Safety
///
/// `out_diagnostic` is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_delivery_queue_dispatch(
    queue: mln_delivery_queue,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        if QUEUES.get(queue)?.dispatch() {
            Ok(())
        } else {
            Err(Error::new(ErrorKind::Busy, "the delivery queue is already dispatching"))
        }
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use core::ffi::c_void;
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::callback::UserData;
    use crate::generated::types::MLN_STATUS_OK;

    /// What a test's callbacks did, as a string of a tag and a kind per call.
    #[derive(Clone)]
    pub(crate) struct Log(Arc<Mutex<String>>);

    struct Entry {
        log: Log,
        tag: char,
    }

    impl Log {
        pub(crate) fn new() -> Self {
            Self(Arc::default())
        }

        /// User data that names this log and `tag`. Leaked, as the calls
        /// that take it may outlive a failing test.
        pub(crate) fn user_data(&self, tag: char) -> UserData {
            UserData::new(self.pointer(tag))
        }

        pub(crate) fn pointer(&self, tag: char) -> *mut c_void {
            Box::into_raw(Box::new(Entry { log: self.clone(), tag })).cast()
        }

        pub(crate) fn take(&self) -> String {
            core::mem::take(&mut *self.0.lock())
        }

        pub(crate) fn record(user_data: UserData, kind: char) {
            // SAFETY: every test's user data is an `Entry` from `pointer`.
            let entry = unsafe { &*user_data.get().cast::<Entry>() };
            let mut log = entry.log.0.lock();
            log.push(entry.tag);
            log.push(kind);
        }

        pub(crate) unsafe extern "C" fn release(user_data: *mut c_void) {
            Self::record(UserData::new(user_data), 'r');
        }

        pub(crate) unsafe extern "C" fn abandon(user_data: *mut c_void) {
            Self::record(UserData::new(user_data), 'a');
        }

        pub(crate) unsafe extern "C" fn wake(user_data: *mut c_void) {
            Self::record(UserData::new(user_data), 'w');
        }
    }

    /// A queue without a wake.
    pub(crate) fn queue() -> mln_delivery_queue {
        let mut queue = 0;
        // SAFETY: null options, a local out-handle and a null diagnostic.
        let status = unsafe { mln_delivery_queue_create(core::ptr::null(), &raw mut queue, core::ptr::null_mut()) };
        assert_eq!(status, MLN_STATUS_OK);
        queue
    }

    /// A queue whose wake counts, with `abandon` as its abandon hook.
    pub(crate) fn queue_with_abandon(abandon: mln_user_data_release) -> (mln_delivery_queue, &'static AtomicUsize) {
        unsafe extern "C" fn count(user_data: *mut c_void) {
            // SAFETY: the counter that `queue_with_abandon` leaked.
            unsafe { &*user_data.cast::<AtomicUsize>() }.fetch_add(1, Ordering::SeqCst);
        }
        let wakes: &'static AtomicUsize = Box::leak(Box::default());
        let options = mln_delivery_queue_options {
            size: size_of::<mln_delivery_queue_options>() as u32,
            wake: mln_wake {
                callback: Some(count),
                user_data: core::ptr::from_ref(wakes).cast_mut().cast(),
                release_user_data: None,
                queue: 0,
            },
            release_abandoned_user_data: abandon,
        };
        let mut queue = 0;
        // SAFETY: local options and out-handle, and a null diagnostic.
        let status = unsafe { mln_delivery_queue_create(&raw const options, &raw mut queue, core::ptr::null_mut()) };
        assert_eq!(status, MLN_STATUS_OK);
        (queue, wakes)
    }

    fn dispatch(queue: mln_delivery_queue) -> mln_status {
        // SAFETY: a null diagnostic.
        unsafe { mln_delivery_queue_dispatch(queue, core::ptr::null_mut()) }
    }

    fn push(queue: mln_delivery_queue, call: impl FnOnce() + Send + 'static) {
        assert!(resolve(queue).unwrap().push(call));
    }

    #[test]
    fn callbacks_may_call_the_library_without_deadlocking() {
        let log = Log::new();
        let (queue, _) = queue_with_abandon(Some(Log::abandon));
        let other = tests::queue();
        let tag = log.user_data('c');
        push(queue, move || {
            // Push to, dispatch and release queues from inside a call.
            push(queue, move || Log::record(tag, 'n'));
            push(other, move || Log::record(tag, 'o'));
            assert_eq!(dispatch(other), MLN_STATUS_OK);
            crate::base::tests::dispose(other);
            let _ = tests::queue();
            Log::record(tag, 'c');
        });
        assert_eq!(dispatch(queue), MLN_STATUS_OK);
        assert_eq!(log.take(), "cocc");
        // A call queued during a dispatch waits for the next one.
        assert_eq!(dispatch(queue), MLN_STATUS_OK);
        assert_eq!(log.take(), "cn");
        crate::base::tests::dispose(queue);
    }
}
