//! Size and count limits applied to untrusted manifests and reads.

use std::num::NonZeroUsize;

const DEFAULT_MAX_MANIFEST_BYTES: usize = 32 * 1024 * 1024;
const DEFAULT_MAX_KERCHUNK_MANIFEST_BYTES: usize = 128 * 1024 * 1024;
const DEFAULT_MAX_CHUNK_BYTES: usize = 128 * 1024 * 1024;
const DEFAULT_MAX_CACHED_MANIFESTS: NonZeroUsize = match NonZeroUsize::new(256) {
    Some(n) => n,
    None => unreachable!(),
};
const DEFAULT_MAX_KERCHUNK_TARGET_URI_BYTES: usize = 64 * 1024;
const DEFAULT_MAX_KERCHUNK_EXPANDED_BYTES: usize = 512 * 1024 * 1024;
const DEFAULT_MAX_HIERARCHY_NODES: usize = 4_096;
const DEFAULT_MAX_HIERARCHY_METADATA_BYTES: usize = 64 * 1024 * 1024;

/// Every size and count limit this crate enforces, in one place.
///
/// Fields are private so every value passes through a `with_*` setter; read them back with the
/// getters of the same name.
///
/// ```
/// use std::num::NonZeroUsize;
/// use zarr_virtual::ReadLimits;
///
/// let limits = ReadLimits::default()
///     .with_max_chunk_bytes(8 * 1024 * 1024)
///     .with_max_cached_manifests(NonZeroUsize::new(16).unwrap());
/// assert_eq!(limits.max_chunk_bytes(), 8 * 1024 * 1024);
/// assert_eq!(limits.max_cached_manifests().get(), 16);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadLimits {
    max_manifest_bytes: usize,
    max_kerchunk_manifest_bytes: usize,
    max_chunk_bytes: usize,
    max_cached_manifests: NonZeroUsize,
    max_kerchunk_target_uri_bytes: usize,
    max_kerchunk_expanded_bytes: usize,
    max_hierarchy_nodes: usize,
    max_hierarchy_metadata_bytes: usize,
}

impl Default for ReadLimits {
    fn default() -> Self {
        Self {
            max_manifest_bytes: DEFAULT_MAX_MANIFEST_BYTES,
            max_kerchunk_manifest_bytes: DEFAULT_MAX_KERCHUNK_MANIFEST_BYTES,
            max_chunk_bytes: DEFAULT_MAX_CHUNK_BYTES,
            max_cached_manifests: DEFAULT_MAX_CACHED_MANIFESTS,
            max_kerchunk_target_uri_bytes: DEFAULT_MAX_KERCHUNK_TARGET_URI_BYTES,
            max_kerchunk_expanded_bytes: DEFAULT_MAX_KERCHUNK_EXPANDED_BYTES,
            max_hierarchy_nodes: DEFAULT_MAX_HIERARCHY_NODES,
            max_hierarchy_metadata_bytes: DEFAULT_MAX_HIERARCHY_METADATA_BYTES,
        }
    }
}

macro_rules! limit {
    ($(#[$doc:meta])* $field:ident, $setter:ident, $ty:ty) => {
        $(#[$doc])*
        #[inline]
        pub fn $field(&self) -> $ty {
            self.$field
        }

        #[doc = concat!("Set [`Self::", stringify!($field), "`].")]
        #[must_use]
        #[inline]
        pub fn $setter(mut self, value: $ty) -> Self {
            self.$field = value;
            self
        }
    };
}

impl ReadLimits {
    limit! {
        /// Maximum decompressed size of one Icechunk snapshot, manifest, or repo object
        /// (default 32 MiB).
        max_manifest_bytes, with_max_manifest_bytes, usize
    }
    limit! {
        /// Maximum size of a Kerchunk v1 JSON manifest (default 128 MiB).
        max_kerchunk_manifest_bytes, with_max_kerchunk_manifest_bytes, usize
    }
    limit! {
        /// Maximum bytes materialised by one read: a chunk, a sub-range, an inline payload, or a
        /// whole external object (default 128 MiB). Enforced on what a request returns, never at
        /// resolution, so `head`-style suffix reads of a large chunk still work.
        max_chunk_bytes, with_max_chunk_bytes, usize
    }
    limit! {
        /// Maximum number of parsed Icechunk manifests kept in memory, FIFO-evicted (default 256).
        max_cached_manifests, with_max_cached_manifests, NonZeroUsize
    }
    limit! {
        /// Maximum length of one Kerchunk target URI after `{{template}}` expansion (default
        /// 64 KiB). Literal targets obey it too.
        max_kerchunk_target_uri_bytes, with_max_kerchunk_target_uri_bytes, usize
    }
    limit! {
        /// Maximum total bytes produced by `{{template}}` expansion across one Kerchunk manifest
        /// (default 512 MiB).
        max_kerchunk_expanded_bytes, with_max_kerchunk_expanded_bytes, usize
    }
    limit! {
        /// Maximum number of nodes discovered while walking an unconsolidated hierarchy
        /// (default 4096).
        max_hierarchy_nodes, with_max_hierarchy_nodes, usize
    }
    limit! {
        /// Maximum cumulative metadata bytes read while walking an unconsolidated hierarchy
        /// (default 64 MiB).
        max_hierarchy_metadata_bytes, with_max_hierarchy_metadata_bytes, usize
    }
}
