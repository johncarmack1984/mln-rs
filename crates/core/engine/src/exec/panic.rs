//! Panics that the library survives. A panic is a bug in the library: the
//! work that hit it fails, with the panic's message, instead of the process.
//! That needs a build that unwinds on a panic; one that aborts, as this
//! workspace's release builds do, ends the process instead.

#[cfg(not(panic = "abort"))]
use std::any::Any;
#[cfg(not(panic = "abort"))]
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Runs `work`, and returns the message of the panic that ended it instead
/// of its result. The panic hook has reported the panic already.
///
/// The state that `work` changed may be half-changed after a panic, so the
/// caller must not rely on it, such as by failing what owns it.
///
/// Under `panic = "abort"`, panics end the process instead of unwinding, so
/// this calls `work` directly and returns `Ok`.
///
/// # Errors
///
/// Returns the panic's message when `work` panicked.
#[cfg_attr(panic = "abort", inline)]
#[cfg_attr(
    panic = "abort",
    expect(clippy::unnecessary_wraps, reason = "matches the unwinding signature when panics abort")
)]
pub fn catch<R>(work: impl FnOnce() -> R) -> Result<R, String> {
    #[cfg(panic = "abort")]
    {
        Ok(work())
    }
    #[cfg(not(panic = "abort"))]
    {
        catch_unwind(AssertUnwindSafe(work)).map_err(|payload| message(&*payload))
    }
}

/// The message of a panic whose payload is `payload`.
#[cfg(not(panic = "abort"))]
#[must_use]
pub(crate) fn message(payload: &(dyn Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "a panic without a message".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returns_the_result_of_work_that_returns() {
        assert_eq!(catch(|| 7), Ok(7));
    }

    #[cfg(not(panic = "abort"))]
    #[test]
    fn returns_the_message_of_a_panic() {
        assert_eq!(catch(|| panic!("static")), Err::<(), _>("static".to_owned()));
        let value = 7;
        assert_eq!(catch(|| panic!("formatted {value}")), Err::<(), _>("formatted 7".to_owned()));
        assert_eq!(catch(|| std::panic::panic_any(7)), Err::<(), _>("a panic without a message".to_owned()));
    }
}
