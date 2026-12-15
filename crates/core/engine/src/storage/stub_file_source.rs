// A stub answers each request with the answer for its resource: the one
// for every kind if it has one, else the one for the resource's kind at the
// time it answers, so that an answer replaced while a request waits (as
// after an error response) answers the retry. It records every request and
// cancellation, and holds the requests that it doesn't answer yet for the
// test to take, answer, or answer again.

use std::sync::{Arc, Weak};

use mln_style::collections::VecMap;
use mln_style::hash::HashMap;
use parking_lot::{Condvar, Mutex};

use crate::exec::queue::Queue;
use crate::storage::file_source::FileSource;
use crate::storage::request::Responder;
use crate::storage::resource::{Kind, Resource};
use crate::storage::response::Response;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResponseType {
    /// Requests wait for a [`poll`](StubFileSource::poll), which the waker
    /// asks for.
    Asynchronous,
    /// Requests are answered inside `load`, and those whose answer is
    /// `None` are held.
    Synchronous,
    /// Requests are held: they wait for `respond_to_all`, or for the test to
    /// take or answer them.
    Manual,
}

/// What answers a request: its response, or `None` to answer it later.
type Answer = Arc<dyn Fn(&Resource) -> Option<Response> + Send + Sync>;

/// What a stub runs when it wants a [`poll`](StubFileSource::poll).
pub(crate) type Waker = Arc<dyn Fn() + Send + Sync>;

struct Pending {
    resource: Resource,
    /// The answer for every kind when the request came, if there was one.
    answer: Option<Answer>,
    responder: Responder,
}

#[derive(Default)]
struct State {
    pending: VecMap<u64, Pending>,
    next_id: u64,
    /// Every resource requested, in order.
    requests: Vec<Resource>,
    /// The requests that [`StubFileSource::respond_held`] answered, which
    /// [`StubFileSource::respond_again`] may answer again.
    answered: Vec<(Resource, Responder)>,
    responders: HashMap<Kind, Answer>,
    /// The answer for every kind; by default the per-kind ones.
    response: Option<Answer>,
    waker: Option<Waker>,
    /// The waker has asked for a poll that hasn't started yet.
    poll_asked: bool,
}

/// A file source for tests, which answers requests with the answers the
/// test sets, at once, at polls or when the test says.
pub struct StubFileSource {
    kind: ResponseType,
    state: Mutex<State>,
    /// Notified when a request is held.
    held: Condvar,
    /// The resources of the requests that their requesters cancelled, in
    /// order.
    cancelled: Arc<Mutex<Vec<Resource>>>,
}

#[expect(clippy::panic, reason = "test-only stub file source fails the test on unexpected requests")]
fn unexpected(resource: &Resource) -> Option<Response> {
    panic!("unexpected {:?} request: {}", resource.kind, resource.url)
}

impl StubFileSource {
    #[must_use]
    pub fn new(kind: ResponseType) -> Self {
        StubFileSource { kind, state: Mutex::default(), held: Condvar::new(), cancelled: Arc::default() }
    }

    /// A stub whose asynchronous requests wait for polls that run in the
    /// turns of `queue`.
    #[must_use]
    pub fn on_queue<S: 'static>(queue: &Queue<S>, kind: ResponseType) -> Arc<Self> {
        let stub = Arc::new(Self::new(kind));
        let (weak, queue) = (Arc::downgrade(&stub), queue.downgrade());
        stub.set_waker(Some(Arc::new(move || {
            let weak = Weak::clone(&weak);
            if let Some(queue) = queue.upgrade() {
                queue.post(move |_| {
                    if let Some(stub) = weak.upgrade() {
                        stub.poll();
                    }
                });
            }
        })));
        stub
    }

    /// Sets what an asynchronous stub runs, on any thread, when it wants the
    /// test to call [`poll`](Self::poll). It asks once until the poll
    /// starts.
    pub(crate) fn set_waker(&self, waker: Option<Waker>) {
        self.state.lock().waker = waker;
    }

    /// Sets the responder for one resource kind.
    pub fn set_response(&self, kind: Kind, responder: impl Fn(&Resource) -> Option<Response> + Send + Sync + 'static) {
        self.state.lock().responders.insert(kind, Arc::new(responder));
    }

    /// Replaces the responder for all kinds.
    pub fn set_global_response(&self, responder: impl Fn(&Resource) -> Option<Response> + Send + Sync + 'static) {
        self.state.lock().response = Some(Arc::new(responder));
    }

    /// Answers `resource` with `answer`, or with the per-kind responder now.
    fn answer(&self, answer: Option<&Answer>, resource: &Resource) -> Option<Response> {
        let answer = match answer {
            Some(answer) => Arc::clone(answer),
            None => match self.state.lock().responders.get(&resource.kind).cloned() {
                Some(answer) => answer,
                None => return unexpected(resource),
            },
        };
        answer(resource)
    }

    /// Answers the requests pending now. Only for `ResponseType::Manual`.
    pub fn respond_to_all(&self) {
        assert_eq!(self.kind, ResponseType::Manual, "this method can only be called with ResponseType::Manual");
        let ids: Vec<u64> = self.state.lock().pending.keys().copied().collect();
        for id in ids {
            // A callback can cancel or start requests, so take each one out
            // of `pending` before calling it.
            let Some(pending) = self.state.lock().pending.remove(&id) else {
                continue;
            };
            if pending.responder.is_cancelled() {
                continue;
            }
            if let Some(res) = self.answer(pending.answer.as_ref(), &pending.resource) {
                pending.responder.send(res);
            }
        }
    }

    /// Answers the waiting requests of an asynchronous stub, on this thread.
    /// A request whose answer is an error, or `None`, waits for the next
    /// poll, which the waker asks for a millisecond later, from another
    /// thread.
    pub(crate) fn poll(&self) {
        let pending: Vec<(u64, Resource, Option<Answer>, Responder)> = {
            let mut state = self.state.lock();
            state.poll_asked = false;
            state.pending.retain(|_, pending| !pending.responder.is_cancelled());
            // A copy: an answer may start or cancel requests.
            state
                .pending
                .iter()
                .map(|(id, pending)| (*id, pending.resource.clone(), pending.answer.clone(), pending.responder.clone()))
                .collect()
        };
        for (id, resource, answer, responder) in pending {
            if responder.is_cancelled() {
                continue;
            }
            if let Some(res) = self.answer(answer.as_ref(), &resource) {
                // A request that failed is retried at the next poll.
                if !res.is_error() {
                    self.state.lock().pending.remove(&id);
                }
                responder.send(res);
            }
        }
        let waker = {
            let mut state = self.state.lock();
            state.pending.retain(|_, pending| !pending.responder.is_cancelled());
            if state.pending.is_empty() || std::mem::replace(&mut state.poll_asked, true) {
                return;
            }
            state.waker.clone()
        };
        // The next timer tick, which leaves the thread that polls free
        // meanwhile.
        if let Some(waker) = waker {
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(1));
                waker();
            });
        }
    }

    /// Every resource requested so far, in order.
    pub fn requests(&self) -> Vec<Resource> {
        self.state.lock().requests.clone()
    }

    /// The resources of the requests that their requesters cancelled so far,
    /// in order.
    pub fn cancelled(&self) -> Vec<Resource> {
        self.cancelled.lock().clone()
    }

    /// The resources of the held requests that their requesters haven't
    /// cancelled, oldest first.
    pub fn held(&self) -> Vec<Resource> {
        let mut state = self.state.lock();
        state.pending.retain(|_, pending| !pending.responder.is_cancelled());
        state.pending.values().map(|pending| pending.resource.clone()).collect()
    }

    /// Takes the oldest held request that `predicate` accepts, for the test
    /// to answer.
    pub fn take_first(&self, predicate: impl Fn(&Resource) -> bool) -> Option<(Resource, Responder)> {
        let mut state = self.state.lock();
        state.pending.retain(|_, pending| !pending.responder.is_cancelled());
        let id = state.pending.iter().find(|(_, pending)| predicate(&pending.resource)).map(|(id, _)| *id)?;
        state.pending.remove(&id).map(|pending| (pending.resource, pending.responder))
    }

    /// Takes the newest held request.
    pub fn take_newest(&self) -> Option<(Resource, Responder)> {
        let mut state = self.state.lock();
        state.pending.retain(|_, pending| !pending.responder.is_cancelled());
        let id = state.pending.keys().next_back().copied()?;
        state.pending.remove(&id).map(|pending| (pending.resource, pending.responder))
    }

    /// Takes every held request, oldest first.
    pub fn take_held(&self) -> Vec<(Resource, Responder)> {
        let mut state = self.state.lock();
        std::mem::take(&mut state.pending)
            .into_iter()
            .map(|(_, pending)| (pending.resource, pending.responder))
            .collect()
    }

    /// Waits until a request is held, and takes the oldest.
    pub fn wait_for_held(&self) -> (Resource, Responder) {
        let mut state = self.state.lock();
        loop {
            state.pending.retain(|_, pending| !pending.responder.is_cancelled());
            if let Some(id) = state.pending.keys().next().copied()
                && let Some(pending) = state.pending.remove(&id)
            {
                return (pending.resource, pending.responder);
            }
            self.held.wait(&mut state);
        }
    }

    /// Answers each held request that `answer` has a response for, which
    /// [`respond_again`](Self::respond_again) may answer again; the others
    /// stay held.
    pub fn respond_held(&self, mut answer: impl FnMut(&Resource) -> Option<Response>) {
        let pending = std::mem::take(&mut self.state.lock().pending);
        for (_, pending) in pending {
            if pending.responder.is_cancelled() {
                continue;
            }
            match answer(&pending.resource) {
                Some(response) => {
                    pending.responder.send(response);
                    self.state.lock().answered.push((pending.resource, pending.responder));
                }
                None => self.hold(pending.resource, pending.answer, pending.responder),
            }
        }
    }

    /// Answers again each request that [`respond_held`](Self::respond_held)
    /// answered, that its requester still waits on, and that `answer` has a
    /// response for, as a source answers a request again when its data
    /// changes.
    pub fn respond_again(&self, mut answer: impl FnMut(&Resource) -> Option<Response>) {
        let answered = {
            let mut state = self.state.lock();
            state.answered.retain(|(_, responder)| !responder.is_cancelled());
            state.answered.clone()
        };
        for (resource, responder) in answered {
            if let Some(response) = answer(&resource) {
                responder.send(response);
            }
        }
    }

    /// Holds a request until a test or a poll answers it.
    fn hold(&self, resource: Resource, answer: Option<Answer>, responder: Responder) {
        let mut state = self.state.lock();
        state.next_id += 1;
        let id = state.next_id;
        state.pending.insert(id, Pending { resource, answer, responder });
        self.held.notify_all();
    }

    fn ask_for_poll(&self) {
        let waker = {
            let mut state = self.state.lock();
            if std::mem::replace(&mut state.poll_asked, true) {
                return;
            }
            state.waker.clone()
        };
        if let Some(waker) = waker {
            waker();
        }
    }
}

impl FileSource for StubFileSource {
    fn load(&self, resource: &Resource, responder: Responder) {
        let cancelled = Arc::clone(&self.cancelled);
        let cancelled_resource = resource.clone();
        responder.on_cancel(move || cancelled.lock().push(cancelled_resource));
        let answer = {
            let mut state = self.state.lock();
            state.requests.push(resource.clone());
            state.response.clone()
        };
        match self.kind {
            ResponseType::Synchronous => match self.answer(answer.as_ref(), resource) {
                Some(res) => responder.send(res),
                None => self.hold(resource.clone(), answer, responder),
            },
            ResponseType::Asynchronous | ResponseType::Manual => {
                self.hold(resource.clone(), answer, responder);
                if self.kind == ResponseType::Asynchronous {
                    self.ask_for_poll();
                }
            }
        }
    }

    fn can_request(&self, _resource: &Resource) -> bool {
        true
    }
}
