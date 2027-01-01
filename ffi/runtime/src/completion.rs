//! Callback-at-submit delivery for asynchronous runtime commands.

use mln_style::error::Error;

type Callback<T> = Box<dyn FnOnce(Result<T, Error>) + Send>;

enum Target<T> {
    Callback(Callback<T>),
    /// The result is discarded, except for a failure, which goes here.
    Discard(fn(Error)),
    Resolved,
}

/// Where an asynchronous runtime command delivers its result once accepted.
///
/// Construct with [`Reply::callback`], [`Reply::discard`] (zero allocations;
/// reports only errors), or [`Reply::ignore`] (zero allocations).
///
/// If submitting the command fails synchronously (returning `Err`), the
/// `Reply` is dropped without being invoked. Once accepted (returning `Ok`),
/// the callback runs exactly once on the completing thread; if the command is
/// dropped before running it receives
/// [`ErrorKind::Cancelled`](mln_style::error::ErrorKind::Cancelled), and if
/// the command panics it receives
/// [`ErrorKind::Failed`](mln_style::error::ErrorKind::Failed).
pub struct Reply<T>(Target<T>);

impl<T> std::fmt::Debug for Reply<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match self.0 {
            Target::Callback(_) => "Callback",
            Target::Discard(_) => "Discard",
            Target::Resolved => "Resolved",
        };
        f.debug_tuple("Reply").field(&kind).finish()
    }
}

impl<T> Reply<T> {
    /// Delivers the command's result to `callback` once it runs.
    #[must_use]
    pub fn callback(callback: impl FnOnce(Result<T, Error>) + Send + 'static) -> Self {
        Self(Target::Callback(Box::new(callback)))
    }

    /// Discards successful results and forwards failures (including
    /// cancellations) to `on_failure` on the resolving thread, allocating
    /// nothing.
    #[must_use]
    pub fn discard(on_failure: fn(Error)) -> Self {
        Self(Target::Discard(on_failure))
    }

    /// Discards all results and errors, allocating nothing.
    #[must_use]
    pub fn ignore() -> Self {
        Self(Target::Discard(|_| {}))
    }

    /// Commits this reply to a [`Resolver`] whose `Drop` cancels or fails it
    /// if unresolved.
    pub(crate) fn into_resolver(self) -> Resolver<T> {
        Resolver { target: self.0 }
    }
}

/// The resolving side of an accepted [`Reply`]. Dropping it unresolved cancels
/// (or, while panicking, fails) the command.
pub(crate) struct Resolver<T> {
    target: Target<T>,
}

impl<T> Resolver<T> {
    /// Delivers `result` to the callback or discard hook.
    pub(crate) fn resolve(mut self, result: Result<T, Error>) {
        self.deliver(result);
    }

    /// Whether the result is discarded, so that a success has nowhere to go.
    pub(crate) fn discards(&self) -> bool {
        matches!(self.target, Target::Discard(_))
    }

    fn deliver(&mut self, result: Result<T, Error>) {
        let outcome = match std::mem::replace(&mut self.target, Target::Resolved) {
            Target::Callback(callback) => mln_engine::exec::panic::catch(move || callback(result)),
            Target::Discard(on_failure) => {
                if let Err(error) = result {
                    mln_engine::exec::panic::catch(move || on_failure(error))
                } else {
                    Ok(())
                }
            }
            Target::Resolved => Ok(()),
        };
        if let Err(panic) = outcome {
            tracing::error!(target: crate::log_target::GENERAL, error = %panic, "reply callback panicked");
        }
    }
}

impl<T> Drop for Resolver<T> {
    fn drop(&mut self) {
        if matches!(self.target, Target::Resolved) {
            return;
        }
        // A command whose work panicked drops its resolver as the panic
        // unwinds.
        let error = if std::thread::panicking() {
            Error::failed("a panic in the library stopped the command")
        } else {
            Error::cancelled("the command was dropped before it ran")
        };
        self.deliver(Err(error));
    }
}

#[cfg(test)]
mod tests {
    use mln_style::error::ErrorKind;

    use super::*;

    #[test]
    fn a_callback_runs_once_with_the_result() {
        let (tx, rx) = std::sync::mpsc::channel();
        let resolver = Reply::<u32>::callback(move |result| tx.send(result).unwrap()).into_resolver();
        assert!(rx.try_recv().is_err());
        resolver.resolve(Ok(3));
        assert_eq!(Ok(3), rx.recv().unwrap());
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn an_unaccepted_reply_drops_without_running() {
        let (tx, rx) = std::sync::mpsc::channel();
        let reply = Reply::<u32>::callback(move |result| tx.send(result).unwrap());
        drop(reply);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn a_dropped_resolver_cancels() {
        let (tx, rx) = std::sync::mpsc::channel();
        let resolver = Reply::<()>::callback(move |result| tx.send(result).unwrap()).into_resolver();
        drop(resolver);
        assert_eq!(ErrorKind::Cancelled, rx.recv().unwrap().unwrap_err().kind());
    }

    #[test]
    #[expect(clippy::disallowed_types, reason = "single-threaded test harness")]
    fn a_discarded_reply_passes_on_only_failures() {
        thread_local! {
            static FAILURES: std::cell::RefCell<Vec<ErrorKind>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let on_failure: fn(Error) = |error| FAILURES.with_borrow_mut(|failures| failures.push(error.kind()));
        Reply::<u32>::discard(on_failure).into_resolver().resolve(Ok(1));
        Reply::<u32>::discard(on_failure).into_resolver().resolve(Err(Error::invalid_argument("bad")));
        drop(Reply::<u32>::discard(on_failure).into_resolver());
        assert_eq!(vec![ErrorKind::InvalidArgument, ErrorKind::Cancelled], FAILURES.take());
    }
}
