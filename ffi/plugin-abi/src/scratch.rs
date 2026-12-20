//! Reusable thread-local scratch buffers and zero-alloc RPC reply buffers
//! shared between Plugin ABI hosts (`ffi/c`) and guests (`ffi/plugin-c`).

use core::cell::Cell;
use core::ops::Deref;

const MAX_RETAINED_SCRATCH: usize = 64 * 1024;
const INLINE_REPLY_CAP: usize = 96;

thread_local! {
    static SCRATCH_A: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
    static SCRATCH_B: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
}

/// Reusable thread-local byte buffer returned to TLS on drop.
///
/// Re-entrant safe: nested borrows take from the secondary slot or allocate a
/// fresh `Vec<u8>`, never panicking on aliasing.
pub struct ScratchBuf(Vec<u8>);

impl ScratchBuf {
    /// Takes a cleared scratch buffer from the current thread's pool (or an
    /// empty `Vec<u8>` if both slots are currently borrowed).
    #[must_use]
    pub fn take() -> Self {
        let mut buf = SCRATCH_A.with(Cell::take);
        if buf.capacity() == 0 {
            let alt = SCRATCH_B.with(Cell::take);
            if alt.capacity() > 0 {
                buf = alt;
            }
        }
        buf.clear();
        Self(buf)
    }

    /// Mutable access to the underlying byte vector.
    pub fn vec_mut(&mut self) -> &mut Vec<u8> {
        &mut self.0
    }
}

impl Deref for ScratchBuf {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl Drop for ScratchBuf {
    fn drop(&mut self) {
        let mut buf = core::mem::take(&mut self.0);
        if buf.capacity() == 0 || buf.capacity() > MAX_RETAINED_SCRATCH {
            return;
        }
        buf.clear();
        let displaced = SCRATCH_A.with(|slot| {
            let prev = slot.take();
            if buf.capacity() >= prev.capacity() {
                slot.set(buf);
                prev
            } else {
                slot.set(prev);
                buf
            }
        });
        if displaced.capacity() > 0 {
            SCRATCH_B.with(|slot| {
                let prev = slot.take();
                if displaced.capacity() >= prev.capacity() {
                    slot.set(displaced);
                } else {
                    slot.set(prev);
                }
            });
        }
    }
}

/// Reply byte buffer avoiding heap allocations on hot RPC paths.
#[derive(Default)]
pub enum ReplyBytes {
    #[default]
    Empty,
    Inline {
        buf: [u8; INLINE_REPLY_CAP],
        len: u8,
    },
    Scratch(ScratchBuf),
    Owned(Vec<u8>),
}

impl ReplyBytes {
    /// Stores `bytes` inline when small (<= 96 bytes), otherwise in a
    /// thread-local [`ScratchBuf`].
    #[must_use]
    pub fn from_slice_inline(bytes: &[u8]) -> Self {
        if bytes.is_empty() {
            Self::Empty
        } else if bytes.len() <= INLINE_REPLY_CAP {
            let mut buf = [0u8; INLINE_REPLY_CAP];
            buf[..bytes.len()].copy_from_slice(bytes);
            Self::Inline { buf, len: bytes.len() as u8 }
        } else {
            let mut scratch = ScratchBuf::take();
            scratch.vec_mut().extend_from_slice(bytes);
            Self::Scratch(scratch)
        }
    }

    /// Borrows the reply bytes as a slice.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Empty => &[],
            Self::Inline { buf, len } => &buf[..usize::from(*len)],
            Self::Scratch(buf) => buf,
            Self::Owned(vec) => vec,
        }
    }
}

impl Deref for ReplyBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_buf_reuses_capacity_and_handles_nested_takes() {
        let mut a = ScratchBuf::take();
        a.vec_mut().extend_from_slice(&[1u8; 256]);
        let mut b = ScratchBuf::take();
        b.vec_mut().extend_from_slice(&[2u8; 128]);
        let mut c = ScratchBuf::take();
        c.vec_mut().extend_from_slice(&[3u8; 64]);
        drop(a);
        drop(b);
        drop(c);

        let reused = ScratchBuf::take();
        assert!(reused.is_empty());
        assert!(reused.0.capacity() >= 256);
    }

    #[test]
    fn scratch_buf_discards_oversized_buffers() {
        let mut huge = ScratchBuf::take();
        huge.vec_mut().resize(MAX_RETAINED_SCRATCH + 1024, 0xAA);
        drop(huge);

        let next = ScratchBuf::take();
        assert!(next.0.capacity() <= MAX_RETAINED_SCRATCH);
    }

    #[test]
    fn reply_bytes_inline_and_scratch_round_trip() {
        assert!(matches!(ReplyBytes::from_slice_inline(&[]), ReplyBytes::Empty));
        let small = ReplyBytes::from_slice_inline(b"hello");
        assert!(matches!(small, ReplyBytes::Inline { .. }));
        assert_eq!(&*small, b"hello");

        let large_data = vec![0x5Au8; INLINE_REPLY_CAP + 10];
        let large = ReplyBytes::from_slice_inline(&large_data);
        assert!(matches!(large, ReplyBytes::Scratch(_)));
        assert_eq!(&*large, large_data.as_slice());
    }
}
