//! The hash maps and sets of mln-rs.
//!
//! Uses [`rustc_hash::FxBuildHasher`], a zero-sized non-cryptographic hasher
//! shared across all targets and crates so maps carry no per-instance seed and
//! avoid inlining a wide sponge into every monomorphized table operation.

/// The [`BuildHasher`](std::hash::BuildHasher) of [`HashMap`] and [`HashSet`].
pub type HashState = rustc_hash::FxBuildHasher;

/// A [`std::collections::HashMap`] with mln-rs's hasher. Create one with
/// `default()`, or `with_capacity_and_hasher(n, HashState::default())`.
#[expect(clippy::disallowed_types, reason = "the one place that names it")]
pub type HashMap<K, V> = std::collections::HashMap<K, V, HashState>;

/// A [`std::collections::HashSet`] with mln-rs's hasher. Create one with
/// `default()`, or `with_capacity_and_hasher(n, HashState::default())`.
#[expect(clippy::disallowed_types, reason = "the one place that names it")]
pub type HashSet<T> = std::collections::HashSet<T, HashState>;

/// A 64-bit hash of `bytes` that is the same for the same bytes throughout the
/// process, to tell whether data changed without keeping a copy of it.
#[must_use]
pub fn hash_bytes(bytes: &[u8]) -> u64 {
    use std::hash::Hasher;
    let mut hasher = std::hash::DefaultHasher::new();
    hasher.write(bytes);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::hash_bytes;

    #[test]
    fn hash_bytes_is_deterministic_and_well_mixed() {
        assert_eq!(hash_bytes(b"tile payload"), hash_bytes(b"tile payload"));
        assert_ne!(hash_bytes(b""), hash_bytes(&[0]));
        assert_ne!(hash_bytes(&[0]), hash_bytes(&[0, 0]));
        assert_ne!(hash_bytes(b"abcdefgh"), hash_bytes(b"abcdefgi"));
        assert_ne!(hash_bytes(b"abcdefgh1"), hash_bytes(b"abcdefgh2"));
        assert_ne!(hash_bytes(b"abcdefgh1"), hash_bytes(b"abcdefgh1\0"));
        assert_ne!(hash_bytes(b"aaaaaaa!aaaaaaaa"), hash_bytes(b"aaaaaaaaaaaaaaa!"));
    }
}
