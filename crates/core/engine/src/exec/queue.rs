//! The work of a thread that owns some state: a [`Queue`] of tasks that take
//! the state by `&mut`, posted from any thread and run by the owning thread
//! in its turns.
//!
//! A task can be posted to run as soon as the owner runs the queue, or once
//! a deadline passes, and a timed task can be cancelled until it runs. A
//! dedicated thread uses [`Queue::run_until_closed`], which parks until a
//! task arrives or the next deadline passes. A host that has its own loop,
//! such as the browser's pump, runs it with [`Queue::run_for`] instead, and
//! learns of new work through the queue's waker.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::sync::{Arc, Weak};
use std::time::Duration;

use mln_style::hash::HashMap;
use mln_style::time::Instant;
use parking_lot::{Condvar, Mutex};

/// A task that runs with the queue's state.
type Task<S> = Box<dyn FnOnce(&mut S) + Send>;

/// What a queue calls, on the posting thread, when work arrives.
pub(crate) type Waker = Arc<dyn Fn() + Send + Sync>;

/// The part of a [`Queue::post_deferred`] that can run user code.
/// Finish it after releasing the locks that order the post.
#[must_use = "finish the post after unlocking"]
pub struct PostEffect(Effect);

enum Effect {
    Empty,
    Wake(Weak<dyn PendingWake>, u64),
    Drop(Box<dyn Send>),
}

/// Erases the queue's state type without keeping the queue or its waker alive.
trait PendingWake: Send + Sync {
    fn wake_if_pending(&self, generation: u64);
}

impl PostEffect {
    /// A post with nothing left to do.
    pub fn empty() -> Self {
        Self(Effect::Empty)
    }

    /// Holds `value` for destruction after the caller unlocks.
    pub fn drop_later(value: impl Send + 'static) -> Self {
        Self(Effect::Drop(Box::new(value)))
    }

    /// Wakes the original registration if work still waits, or drops the
    /// rejected task on this thread.
    pub fn finish(self) {
        match self.0 {
            Effect::Empty => {}
            Effect::Wake(queue, generation) => {
                if let Some(queue) = queue.upgrade() {
                    queue.wake_if_pending(generation);
                }
            }
            Effect::Drop(value) => drop(value),
        }
    }
}

/// How many cancelled deadlines the heap keeps, beyond one per waiting timed
/// task, before it drops them all.
const CANCELLED_SLACK: usize = 64;

/// A queue of tasks that take `&mut S`, which the thread that runs the queue
/// owns. Cheap to clone: clones are handles to the same queue.
///
/// Tasks run in the order they were posted, and a timed task once its
/// deadline passed, before the tasks of the same turn. A closed queue
/// rejects new tasks so they can't keep it alive through their own handles.
pub struct Queue<S> {
    inner: Arc<Inner<S>>,
}

/// A handle to a [`Queue`] that doesn't keep it alive: what it posts once
/// the queue is gone drops.
pub struct WeakQueue<S> {
    inner: Weak<Inner<S>>,
}

/// Names a timed task of a [`Queue`], for [`Queue::cancel`]. Each one that
/// a queue hands out names a task of its own, if any: a timed task that a
/// closed queue got, or whose deadline never comes, has a key that names
/// nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TimedTask(u64);

struct Inner<S> {
    state: Mutex<State<S>>,
    /// Signalled when a task arrives or the queue is woken, or a timed task
    /// is cancelled.
    signal: Condvar,
}

struct State<S> {
    tasks: VecDeque<Entry<S>>,
    waker: Option<Waker>,
    waker_generation: u64,
    /// The timed tasks that wait, by key.
    timed: HashMap<u64, Task<S>>,
    /// The deadlines of the timed tasks, earliest first, and of those due
    /// at once, the first posted first. A cancelled task's deadline stays
    /// until it reaches the top, or until the deadlines number more than
    /// twice the waiting tasks plus [`CANCELLED_SLACK`].
    deadlines: BinaryHeap<Reverse<(Instant, u64)>>,
    /// Counts the timed tasks, for their keys.
    posted: u64,
    /// A task arrived or the queue was woken since the owner last parked.
    signalled: bool,
    /// A stop task ran since the last [`Queue::run`] began.
    stopped: bool,
    closed: bool,
}

enum Entry<S> {
    Task(Task<S>),
    Stop,
}

impl<S> State<S> {
    /// The deadline and key of the earliest timed task that waits, after
    /// dropping the cancelled deadlines before it.
    fn next_timed(&mut self) -> Option<(Instant, u64)> {
        while let Some(&Reverse((deadline, key))) = self.deadlines.peek() {
            if self.timed.contains_key(&key) {
                return Some((deadline, key));
            }
            self.deadlines.pop();
        }
        None
    }

    /// Takes the earliest timed task whose deadline is `now` or before.
    fn take_due(&mut self, now: Instant) -> Option<Task<S>> {
        let (deadline, key) = self.next_timed()?;
        if deadline > now {
            return None;
        }
        self.deadlines.pop();
        self.timed.remove(&key)
    }
}

impl<S> Clone for Queue<S> {
    fn clone(&self) -> Self {
        Queue { inner: Arc::clone(&self.inner) }
    }
}

impl<S> Clone for WeakQueue<S> {
    fn clone(&self) -> Self {
        WeakQueue { inner: Weak::clone(&self.inner) }
    }
}

impl<S> Default for Queue<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S> Queue<S> {
    #[must_use]
    pub fn new() -> Self {
        Queue {
            inner: Arc::new(Inner {
                state: Mutex::new(State {
                    tasks: VecDeque::new(),
                    waker: None,
                    waker_generation: 0,
                    timed: HashMap::default(),
                    deadlines: BinaryHeap::new(),
                    posted: 0,
                    signalled: false,
                    stopped: false,
                    closed: false,
                }),
                signal: Condvar::new(),
            }),
        }
    }

    /// Runs `task` on the queue's thread, after the tasks posted before it.
    pub fn post(&self, task: impl FnOnce(&mut S) + Send + 'static) {
        self.inner.post(Entry::Task(Box::new(task)));
    }

    /// Enqueues and signals the queue immediately, deferring the waker or
    /// the drop of a rejected task until [`PostEffect::finish`]. The owner
    /// may run the task before then.
    pub fn post_deferred(&self, task: impl FnOnce(&mut S) + Send + 'static) -> PostEffect
    where
        S: 'static,
    {
        self.try_post(task).unwrap_or_else(|task| PostEffect(Effect::Drop(task)))
    }

    /// Like [`post_deferred`](Self::post_deferred), but returns the task to
    /// the caller if the queue is closed. Finish a successful post after
    /// releasing any locks that order it.
    pub fn try_post(&self, task: impl FnOnce(&mut S) + Send + 'static) -> Result<PostEffect, Task<S>>
    where
        S: 'static,
    {
        let Some(generation) = self.inner.push(Entry::Task(Box::new(task)))? else {
            return Ok(PostEffect::empty());
        };
        let queue = Arc::downgrade(&self.inner);
        Ok(PostEffect(Effect::Wake(queue, generation)))
    }

    /// Runs `task` on the queue's thread in its first turn once `deadline`
    /// passed, before the turn's other tasks, unless it's
    /// [`cancel`](Self::cancel)led first.
    pub fn post_at(&self, deadline: Instant, task: impl FnOnce(&mut S) + Send + 'static) -> TimedTask {
        let mut state = self.inner.state.lock();
        let key = state.posted;
        state.posted += 1;
        if state.closed {
            drop(state);
            drop(task);
            return TimedTask(key);
        }
        state.timed.insert(key, Box::new(task));
        state.deadlines.push(Reverse((deadline, key)));
        drop(state);
        self.wake();
        TimedTask(key)
    }

    /// [`post_at`](Self::post_at) `delay` from now. A delay past what an
    /// `Instant` can hold never comes.
    pub fn post_after(&self, delay: Duration, task: impl FnOnce(&mut S) + Send + 'static) -> TimedTask {
        if let Some(deadline) = Instant::now().checked_add(delay) {
            return self.post_at(deadline, task);
        }
        let mut state = self.inner.state.lock();
        state.posted += 1;
        TimedTask(state.posted - 1)
    }

    /// Drops the timed task that `task` names, on this thread, unless it
    /// has begun to run or dropped already: it never runs, and from now on
    /// [`next_deadline`](Self::next_deadline) and the queue's parking no
    /// longer wait for it. A host that armed a timeout for its deadline
    /// before still sees that timeout end.
    pub fn cancel(&self, task: TimedTask) {
        let cancelled = {
            let mut state = self.inner.state.lock();
            let cancelled = state.timed.remove(&task.0);
            if state.deadlines.len() > 2 * state.timed.len() + CANCELLED_SLACK {
                let State { timed, deadlines, .. } = &mut *state;
                deadlines.retain(|Reverse((_, key))| timed.contains_key(key));
            }
            cancelled
        };
        if cancelled.is_some() {
            // A thread that parks until the task's deadline waits for the
            // next one instead.
            self.inner.signal.notify_all();
        }
        // Outside the lock: a task's drop may post to the queue.
        drop(cancelled);
    }

    /// Calls `waker`, from the posting thread, whenever a task arrives or
    /// the queue is woken, so that a host that runs the queue with
    /// [`run_once`](Self::run_once) or [`run_for`](Self::run_for) knows to
    /// run it. A deferred post skips the wake if the queue has drained or
    /// the registration has changed. A timed task calls it when it's posted,
    /// not when its deadline passes.
    pub fn set_waker(&self, waker: Option<Waker>) {
        let mut state = self.inner.state.lock();
        state.waker_generation = state.waker_generation.wrapping_add(1);
        let previous = std::mem::replace(&mut state.waker, waker);
        drop(state);
        drop(previous);
    }

    /// Wakes the queue's thread, as a task would.
    pub fn wake(&self) {
        let waker = {
            let mut state = self.inner.state.lock();
            state.signalled = true;
            state.waker.clone()
        };
        self.inner.signal.notify_all();
        if let Some(waker) = waker {
            waker();
        }
    }

    /// Runs the timed tasks whose deadline passed, then the tasks waiting
    /// now and those they post, with `state`, until none waits. Returns
    /// whether any task ran.
    pub fn run_once(&self, state: &mut S) -> bool {
        self.run_once_by(state, Instant::now(), || false)
    }

    /// Runs at most one ready task in the order of [`run_once`](Self::run_once).
    /// The owner schedules another turn if work remains.
    pub fn run_one(&self, state: &mut S) -> bool {
        self.run_once_by(state, Instant::now(), || true)
    }

    /// Runs tasks in the same order as [`run_once`](Self::run_once), checking
    /// the budget after each task so that even a zero budget makes progress.
    /// Wakes the host again if the budget expires with work ready to run.
    /// Returns whether any task ran.
    pub fn run_for(&self, state: &mut S, budget: Duration) -> bool {
        self.run_for_by(state, budget, Instant::now)
    }

    fn run_for_by(&self, state: &mut S, budget: Duration, mut clock: impl FnMut() -> Instant) -> bool {
        let start = clock();
        self.run_once_by(state, start, || {
            let now = clock();
            if now.saturating_duration_since(start) < budget {
                return false;
            }
            if self.has_pending_by(|| now) {
                self.wake();
            }
            true
        })
    }

    /// [`run_once`](Self::run_once), with the timed tasks whose deadline is
    /// `now` or before taken as passed, whatever the time is: for a caller
    /// that keeps time by a clock of its own, such as the benchmarks'
    /// simulated network, whose deadlines it gives by that clock too.
    #[cfg(any(test, feature = "bench"))]
    #[doc(hidden)]
    pub(crate) fn run_once_at(&self, state: &mut S, now: Instant) -> bool {
        self.run_once_by(state, now, || false)
    }

    fn run_once_by(&self, state: &mut S, now: Instant, mut stop: impl FnMut() -> bool) -> bool {
        let mut ran = false;
        loop {
            let task = {
                let mut queue = self.inner.state.lock();
                if queue.closed {
                    return ran;
                }
                queue.take_due(now)
            };
            let Some(task) = task else { break };
            task(state);
            ran = true;
            if stop() {
                return true;
            }
        }
        loop {
            let entry = {
                let mut queue = self.inner.state.lock();
                if queue.closed {
                    return ran;
                }
                queue.tasks.pop_front()
            };
            match entry {
                Some(Entry::Task(task)) => task(state),
                Some(Entry::Stop) => self.inner.state.lock().stopped = true,
                None => return ran,
            }
            ran = true;
            if stop() {
                return true;
            }
        }
    }

    /// Whether a task waits for [`run_once`](Self::run_once), or a timed
    /// task's deadline passed.
    #[must_use]
    pub fn has_pending(&self) -> bool {
        self.has_pending_by(Instant::now)
    }

    fn has_pending_by(&self, now: impl FnOnce() -> Instant) -> bool {
        let mut state = self.inner.state.lock();
        !state.tasks.is_empty() || state.next_timed().is_some_and(|(deadline, _)| deadline <= now())
    }

    /// The deadline of the earliest timed task that waits, which a
    /// cancelled one no longer does.
    #[must_use]
    pub fn next_deadline(&self) -> Option<Instant> {
        self.inner.state.lock().next_timed().map(|(deadline, _)| deadline)
    }

    /// Sleeps until a task arrives or the queue is woken, or the next timed
    /// task is due. It returns at once when that happened since it last
    /// returned, as while the queue was running.
    pub fn park(&self) {
        self.park_until(None);
    }

    /// [`park`](Self::park), but returns at `deadline` at the latest.
    pub fn park_until(&self, deadline: Option<Instant>) {
        let mut state = self.inner.state.lock();
        while !state.signalled {
            // Again after each wait: a cancel may have taken the earliest.
            let deadline = match (deadline, state.next_timed().map(|(deadline, _)| deadline)) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            match deadline {
                Some(deadline) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return;
                    }
                    self.inner.signal.wait_for(&mut state, deadline - now);
                }
                None => self.inner.signal.wait(&mut state),
            }
        }
        state.signalled = false;
    }

    /// Runs the queue with `state` on this thread until a stop task runs,
    /// parking while it has nothing to do: what a thread of its own does.
    pub fn run(&self, state: &mut S) {
        self.run_with(state, |_| {});
    }

    /// Runs a dedicated worker until [`stop`](Self::stop), closing the queue
    /// before dropping its state, even if initialization or a task unwinds.
    pub fn run_until_closed(&self, make: impl FnOnce() -> S) {
        struct Close<'a, S>(&'a Queue<S>);
        impl<S> Drop for Close<'_, S> {
            fn drop(&mut self) {
                self.0.close();
            }
        }

        // Guard initialization, then move the guard so it drops before
        // state and rejects posts from handles that state owns.
        let on_init = Close(self);
        let mut state = make();
        let _before_state = on_init;
        self.run(&mut state);
    }

    /// [`run`](Self::run), and `each_turn` after each turn, before the
    /// queue parks, for an owner with work of its own on this thread, which
    /// wakes the queue when it has some.
    pub fn run_with(&self, state: &mut S, mut each_turn: impl FnMut(&mut S)) {
        self.inner.state.lock().stopped = false;
        loop {
            self.run_once(state);
            each_turn(state);
            if self.is_stopped() {
                return;
            }
            self.park();
        }
    }

    /// Ends the [`run`](Self::run) in progress, or the next one, at the end
    /// of the turn that runs this stop task: once the tasks posted before it
    /// ran, and those that wait in the same turn after it.
    pub fn stop(&self) {
        self.inner.post(Entry::Stop);
    }

    /// Whether a stop task ran since the last [`run`](Self::run) began, for
    /// a host that runs the queue with [`run_once`](Self::run_once).
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.inner.state.lock().stopped
    }

    /// Whether the queue rejects new tasks.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.inner.state.lock().closed
    }

    /// Drops waiting tasks and rejects future posts, for an owner that
    /// runs the queue no more.
    pub fn close(&self) {
        let (tasks, timed) = {
            let mut state = self.inner.state.lock();
            state.closed = true;
            state.deadlines.clear();
            (std::mem::take(&mut state.tasks), std::mem::take(&mut state.timed))
        };
        // Outside the lock: a task's drop may post to the queue.
        drop(tasks);
        drop(timed);
    }

    /// A handle that doesn't keep the queue alive.
    #[must_use]
    pub fn downgrade(&self) -> WeakQueue<S> {
        WeakQueue { inner: Arc::downgrade(&self.inner) }
    }
}

impl<S> WeakQueue<S> {
    /// The queue, unless it's gone.
    #[must_use]
    pub fn upgrade(&self) -> Option<Queue<S>> {
        self.inner.upgrade().map(|inner| Queue { inner })
    }
}

impl<S> Inner<S> {
    fn post(&self, entry: Entry<S>) {
        if let Ok(Some(generation)) = self.push(entry) {
            self.wake_if_pending(generation);
        }
    }

    /// Signals the owner and returns the registration to wake, if any.
    fn push(&self, entry: Entry<S>) -> Result<Option<u64>, Task<S>> {
        let mut state = self.state.lock();
        if state.closed {
            return match entry {
                Entry::Task(task) => Err(task),
                Entry::Stop => Ok(None),
            };
        }
        state.tasks.push_back(entry);
        state.signalled = true;
        let generation = state.waker.as_ref().map(|_| state.waker_generation);
        drop(state);
        self.signal.notify_one();
        Ok(generation)
    }
}

impl<S> PendingWake for Inner<S> {
    fn wake_if_pending(&self, generation: u64) {
        let state = self.state.lock();
        if state.waker_generation != generation || state.tasks.is_empty() {
            return;
        }
        let waker = state.waker.clone();
        drop(state);
        if let Some(waker) = waker {
            waker();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn tasks_run_in_order_with_the_state() {
        let queue = Queue::<Vec<u32>>::new();
        for i in 0..5 {
            queue.post(move |state| state.push(i));
        }
        let mut state = Vec::new();
        assert!(queue.run_once(&mut state));
        assert_eq!(state, [0, 1, 2, 3, 4]);
        assert!(!queue.run_once(&mut state));
    }

    #[test]
    fn a_task_posted_by_a_task_runs_in_the_same_turn() {
        let queue = Queue::<u32>::new();
        let again = queue.clone();
        queue.post(move |count| {
            *count += 1;
            again.post(|count| *count += 1);
        });
        let mut count = 0;
        queue.run_once(&mut count);
        assert_eq!(count, 2);
    }

    #[test]
    fn a_budgeted_turn_yields_and_wakes_for_the_tasks_left() {
        let queue = Queue::<Vec<u8>>::new();
        let start = Instant::now();
        let budget = Duration::from_millis(8);
        let clock = Arc::new(Mutex::new(start));
        queue.post_at(start, |state| state.push(1));
        let task_clock = Arc::clone(&clock);
        queue.post(move |state| {
            state.push(2);
            *task_clock.lock() += budget;
        });
        queue.post(|state| state.push(3));
        queue.post_at(start + HOUR, |state| state.push(4));
        let wakes = Arc::new(AtomicUsize::new(0));
        let waker = Arc::clone(&wakes);
        queue.set_waker(Some(Arc::new(move || {
            waker.fetch_add(1, Ordering::Relaxed);
        })));

        let mut state = Vec::new();
        assert!(queue.run_for_by(&mut state, budget, || *clock.lock()));
        assert_eq!(state, [1, 2]);
        assert_eq!(wakes.load(Ordering::Relaxed), 1);

        assert!(queue.run_for_by(&mut state, Duration::ZERO, || *clock.lock()));
        assert_eq!(state, [1, 2, 3]);
        assert_eq!(wakes.load(Ordering::Relaxed), 1, "a future timer does not need an immediate wake");
    }

    /// Long enough that no timed task posted for it falls due while a test
    /// runs.
    const HOUR: Duration = Duration::from_secs(3600);

    #[test]
    fn timed_tasks_run_once_due_earliest_first_before_the_turns_tasks() {
        let queue = Queue::<Vec<&str>>::new();
        queue.post_after(3 * HOUR, |state| state.push("last"));
        queue.post_after(2 * HOUR, |state| state.push("second"));
        queue.post_after(HOUR, |state| state.push("first"));
        queue.post(|state| state.push("task"));
        let first = queue.next_deadline().expect("the first's deadline");
        // Of the tasks due at once, the first posted runs first.
        queue.post_at(first, |state| state.push("first too"));
        let mut state = Vec::new();
        queue.run_once(&mut state);
        assert_eq!(state, ["task"]);
        queue.post(|state| state.push("task"));
        // An hour after the first is due, the second is too, and the last
        // isn't.
        queue.run_once_at(&mut state, first + HOUR);
        assert_eq!(state, ["task", "first", "first too", "second", "task"]);
        assert!(queue.next_deadline().is_some_and(|last| last > first + HOUR));
    }

    #[test]
    fn a_cancelled_timed_task_drops_and_never_runs() {
        struct Counted(Arc<AtomicUsize>);
        impl Drop for Counted {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let dropped = Arc::new(AtomicUsize::new(0));
        let queue = Queue::<Vec<&str>>::new();
        let counted = Counted(Arc::clone(&dropped));
        let cancelled = queue.post_after(Duration::ZERO, move |state| {
            drop(counted);
            state.push("cancelled");
        });
        let kept = queue.post_after(Duration::ZERO, |state| state.push("kept"));
        queue.cancel(cancelled);
        assert_eq!(dropped.load(Ordering::SeqCst), 1, "the cancel drops the task");
        let mut state = Vec::new();
        queue.run_once(&mut state);
        assert_eq!(state, ["kept"]);
        // A key whose task ran, or that was cancelled, names nothing.
        queue.cancel(kept);
        queue.cancel(cancelled);
        assert!(!queue.run_once(&mut state));
    }

    #[test]
    fn next_deadline_and_has_pending_skip_cancelled_tasks() {
        let queue = Queue::<()>::new();
        queue.post_after(HOUR, |()| {});
        let later = queue.next_deadline();
        // A delay past what an `Instant` holds never comes.
        queue.post_after(Duration::MAX, |()| {});
        assert_eq!(queue.next_deadline(), later);
        let due = queue.post_after(Duration::ZERO, |()| {});
        assert!(queue.has_pending());
        queue.cancel(due);
        assert_eq!(queue.next_deadline(), later);
        assert!(!queue.has_pending());
        assert!(!queue.run_once(&mut ()));
    }

    /// A park waits on the platform's clock until the next live timed task
    /// is due: on a slow machine it returns later, never sooner.
    #[test]
    fn a_park_returns_once_the_next_live_timed_task_is_due() {
        let queue = Queue::<()>::new();
        let cancelled = queue.post_after(Duration::ZERO, |()| {});
        queue.cancel(cancelled);
        queue.post_after(Duration::from_millis(10), |()| {});
        // The posts signalled the queue, so the first park returns at once.
        queue.park();
        queue.park();
        assert!(queue.has_pending());
    }

    #[test]
    fn a_park_returns_at_its_bound_before_the_next_timed_task() {
        let queue = Queue::<()>::new();
        // The deadline of a task that ran: a time that has passed.
        queue.post_after(Duration::ZERO, |()| {});
        let passed = queue.next_deadline();
        queue.run_once(&mut ());
        queue.post_after(HOUR, |()| {});
        queue.park();
        queue.park_until(passed);
        assert!(!queue.has_pending());
    }

    #[test]
    fn cancelled_deadlines_stay_bounded_by_the_waiting_tasks() {
        let queue = Queue::<()>::new();
        let kept: Vec<_> = (0..10).map(|_| queue.post_after(HOUR, |()| {})).collect();
        for _ in 0..10_000 {
            let task = queue.post_after(HOUR, |()| {});
            queue.cancel(task);
        }
        let state = queue.inner.state.lock();
        assert_eq!(state.timed.len(), kept.len());
        assert!(state.deadlines.len() <= 2 * kept.len() + CANCELLED_SLACK + 1);
    }

    #[test]
    fn run_returns_after_the_turn_of_its_stop_and_runs_again() {
        let queue = Queue::<u32>::new();
        queue.post(|count| *count += 1);
        queue.stop();
        queue.post(|count| *count += 10);
        let mut count = 0;
        queue.run(&mut count);
        assert_eq!(count, 11);
        assert!(queue.is_stopped());
        queue.stop();
        queue.post(|count| *count += 100);
        queue.run(&mut count);
        assert_eq!(count, 111);
    }

    #[test]
    fn run_from_another_thread_waits_for_its_tasks() {
        let queue = Queue::<u32>::new();
        let handle = queue.clone();
        let thread = std::thread::spawn(move || {
            let mut count = 0;
            handle.run(&mut count);
            count
        });
        for _ in 0..10 {
            queue.post(|count| *count += 1);
        }
        queue.post_after(Duration::from_millis(5), |count| *count += 100);
        queue.post_after(Duration::from_millis(10), |_| {});
        let stop = queue.clone();
        queue.post_after(Duration::from_millis(10), move |_| stop.stop());
        assert_eq!(thread.join().unwrap(), 110);
    }

    #[rstest::rstest]
    #[case::stop(false)]
    #[case::task_panic(true)]
    fn a_worker_closes_its_queue_before_dropping_state(#[case] panics: bool) {
        struct Worker(Queue<Self>, std::sync::mpsc::Sender<bool>);
        impl Drop for Worker {
            fn drop(&mut self) {
                let _ = self.1.send(self.0.is_closed());
            }
        }

        let queue = Queue::new();
        let (tx, closed) = std::sync::mpsc::channel();
        let waiting = Arc::new(());
        let weak = Arc::downgrade(&waiting);
        queue.post_after(HOUR, move |_| drop(waiting));
        if panics {
            queue.post(|_| panic!("task failed"));
        } else {
            queue.stop();
        }
        let own = queue.clone();
        let thread = std::thread::spawn(move || own.run_until_closed(|| Worker(own.clone(), tx)));
        assert_eq!(thread.join().is_err(), panics);
        assert_eq!(closed.try_recv(), Ok(true));
        assert!(weak.upgrade().is_none());
        assert!(queue.try_post(|_| {}).is_err());
    }

    #[test]
    fn a_worker_closes_its_queue_if_initialization_panics() {
        let queue = Queue::<()>::new();
        let own = queue.clone();
        let thread = std::thread::spawn(move || own.run_until_closed(|| panic!("initialization failed")));
        assert!(thread.join().is_err());
        assert!(queue.is_closed());
    }

    #[test]
    fn a_closed_queue_drops_what_waits_and_what_comes() {
        struct Counted(Arc<AtomicUsize>);
        impl Drop for Counted {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let dropped = Arc::new(AtomicUsize::new(0));
        let queue = Queue::<()>::new();
        let (waiting, timed) = (Counted(Arc::clone(&dropped)), Counted(Arc::clone(&dropped)));
        // Each task holds a handle to its own queue.
        let own = queue.clone();
        queue.post(move |()| drop((waiting, own)));
        queue.post_after(HOUR, move |()| drop(timed));
        queue.close();
        assert_eq!(dropped.load(Ordering::SeqCst), 2);
        let (late, late_timed) = (Counted(Arc::clone(&dropped)), Counted(Arc::clone(&dropped)));
        queue.post(move |()| drop(late));
        queue.post_after(Duration::ZERO, move |()| drop(late_timed));
        assert_eq!(dropped.load(Ordering::SeqCst), 4);
        assert_eq!(queue.next_deadline(), None);
        assert!(!queue.run_once(&mut ()));
        let weak = queue.downgrade();
        drop(queue);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn a_deferred_post_wakes_only_when_finished() {
        let queue = Queue::<()>::new();
        let (wake, woken) = std::sync::mpsc::channel();
        queue.set_waker(Some(Arc::new(move || wake.send(()).unwrap())));
        let post = queue.post_deferred(|()| {});
        assert!(woken.try_recv().is_err());
        post.finish();
        assert_eq!(woken.try_recv(), Ok(()));
    }

    #[test]
    fn a_rejected_task_lives_until_the_post_is_finished() {
        let queue = Queue::<()>::new();
        queue.close();
        let held = Arc::new(());
        let weak = Arc::downgrade(&held);
        let post = queue.post_deferred(move |()| drop(held));
        assert!(weak.upgrade().is_some());
        post.finish();
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn a_deferred_post_does_not_keep_a_removed_waker_alive() {
        let queue = Queue::<()>::new();
        let (wake, woken) = std::sync::mpsc::channel();
        queue.set_waker(Some(Arc::new(move || wake.send(()).unwrap())));
        let post = queue.post_deferred(|()| {});
        queue.set_waker(None);
        assert_eq!(woken.try_recv(), Err(std::sync::mpsc::TryRecvError::Disconnected));
        post.finish();
    }

    #[test]
    fn a_deferred_post_does_not_wake_a_replacement() {
        let queue = Queue::<()>::new();
        queue.set_waker(Some(Arc::new(|| panic!("retired waker"))));
        let post = queue.post_deferred(|()| {});
        queue.set_waker(Some(Arc::new(|| panic!("replacement waker"))));
        post.finish();
    }

    #[test]
    fn a_deferred_post_needs_no_wake_after_the_queue_drains() {
        let queue = Queue::<u32>::new();
        queue.set_waker(Some(Arc::new(|| panic!("the queue already drained"))));
        let post = queue.post_deferred(|count| *count += 1);
        let mut count = 0;
        queue.run_once(&mut count);
        assert_eq!(count, 1);
        post.finish();
    }

    #[test]
    fn the_waker_hears_of_posts_and_wakes() {
        let woken = Arc::new(AtomicUsize::new(0));
        let queue = Queue::<()>::new();
        let counter = Arc::clone(&woken);
        queue.set_waker(Some(Arc::new(move || {
            counter.fetch_add(1, Ordering::SeqCst);
        })));
        queue.post(|()| {});
        queue.wake();
        queue.post_after(Duration::from_secs(60), |()| {});
        assert_eq!(woken.load(Ordering::SeqCst), 3);
        assert!(queue.has_pending());
        queue.run_once(&mut ());
        assert!(!queue.has_pending());
    }
}
