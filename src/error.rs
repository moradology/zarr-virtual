//! Error type shared by every store, resolver, and manifest parser in this crate.

/// Anything that can go wrong parsing a manifest, resolving a virtual chunk, or reading bytes
/// through a [`ZarrStore`](crate::ZarrStore).
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum VirtualStoreError {
    /// Metadata or manifest bytes are not valid JSON.
    #[error("metadata is not valid JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// A required metadata field is absent.
    #[error("metadata field {field} is missing")]
    MissingField {
        /// Name of the missing field.
        field: &'static str,
    },
    /// A metadata field (or binary structure) is present but malformed.
    #[error("metadata field {field} has an unexpected shape: {detail}")]
    BadField {
        /// Name of the offending field.
        field: &'static str,
        /// Human-readable description of the problem.
        detail: String,
    },
    /// The manifest or metadata declares a format version this crate does not read.
    #[error("unsupported format version {0}")]
    UnsupportedVersion(u64),
    /// The input uses a feature this crate does not implement (e.g. a compressed manifest
    /// location dictionary or a non-regular chunk grid).
    #[error("unsupported {feature}: {detail}")]
    Unsupported {
        /// Short feature name.
        feature: &'static str,
        /// Human-readable description of what was encountered.
        detail: String,
    },
    /// Compressed Icechunk metadata could not be decompressed.
    #[error("failed to decompress {what}: {detail}")]
    Decompress {
        /// What was being decompressed (e.g. `"icechunk metadata"`).
        what: &'static str,
        /// Decoder error detail.
        detail: String,
    },
    /// The store root is not a Zarr hierarchy.
    #[error("prefix is not a Zarr store (looked for {searched})")]
    NotAZarrStore {
        /// Keys that were probed.
        searched: &'static str,
    },
    /// A requested group does not exist.
    #[error("group {path:?} not found")]
    GroupNotFound {
        /// Requested group path.
        path: String,
    },
    /// Caller-supplied Icechunk ref (branch / tag / snapshot) is invalid.
    #[error("invalid reference: {detail}")]
    InvalidRef {
        /// Human-readable description of the problem.
        detail: String,
    },
    /// Key or object not found at the origin.
    #[error("store or key {key:?} not found at origin")]
    NotFound {
        /// Missing key.
        key: String,
    },
    /// Store I/O failure on `key`.
    #[error("store I/O error on key {key:?}: {message}")]
    Io {
        /// Key being accessed.
        key: String,
        /// Underlying error message.
        message: String,
    },
    /// The store does not support the requested operation (e.g. prefix listing over plain HTTP).
    #[error("unsupported store operation: {detail}")]
    UnsupportedOperation {
        /// Human-readable description.
        detail: String,
    },
    /// URL blocked by the allowlist, the remote-to-local SSRF guard, or a virtual chunk
    /// container policy.
    #[error("access forbidden: {0}")]
    Forbidden(String),
    /// A manifest references a target that cannot be read.
    #[error("origin error or truncated response reading {key:?}: {detail}")]
    UpstreamError {
        /// Logical chunk key (or URI) being read.
        key: String,
        /// Underlying reason.
        detail: String,
    },
    /// The source object changed between reads (validator mismatch).
    #[error("source object {key:?} changed concurrently during read")]
    SourceChanged {
        /// Key whose validator no longer matches.
        key: String,
    },
    /// A chunk reference exceeds the configured per-chunk size cap.
    #[error("chunk {chunk_key:?} size {bytes} exceeds cap {cap} bytes")]
    ChunkTooLarge {
        /// Logical chunk key or URI.
        chunk_key: String,
        /// Requested size in bytes.
        bytes: usize,
        /// Configured cap in bytes.
        cap: usize,
    },
    /// A chunk is absent and the caller indicated no fill value is available.
    #[error("chunk {chunk_key:?} is missing and array has no fill value")]
    MissingChunk {
        /// Logical chunk key.
        chunk_key: String,
    },
    /// A byte range is out of bounds or overflows `u64`.
    #[error("invalid byte range for {chunk_key:?}: {detail}")]
    InvalidRange {
        /// Logical chunk key or URI.
        chunk_key: String,
        /// Human-readable description.
        detail: String,
    },
    /// An error from the embedder's own backing store that has no dedicated variant here (for
    /// example an HTTP 403 or a timeout from a custom transport). It is carried opaquely so a
    /// bridge between this crate's [`ZarrStore`](crate::ZarrStore) and another store trait can
    /// round-trip its native error type through
    /// [`downcast_ref`](https://doc.rust-lang.org/std/error/trait.Error.html#method.downcast_ref)
    /// on [`Self::backing_source`].
    #[error("{0}")]
    Backing(#[source] Box<dyn std::error::Error + Send + Sync + 'static>),
    /// A configured size limit was exceeded.
    #[error("{kind} ({computed}) exceeds configured cap ({cap})")]
    CapExceeded {
        /// Which limit.
        kind: &'static str,
        /// Observed value.
        computed: usize,
        /// Configured limit.
        cap: usize,
    },
}

impl VirtualStoreError {
    /// Wrap an arbitrary backing-store error (see [`Self::Backing`]).
    pub fn backing<E>(err: E) -> Self
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        Self::Backing(Box::new(err))
    }

    /// The opaque backing-store error carried by [`Self::Backing`], if any.
    pub fn backing_source(&self) -> Option<&(dyn std::error::Error + Send + Sync + 'static)> {
        match self {
            Self::Backing(err) => Some(err.as_ref()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::VirtualStoreError;

    #[derive(Debug, thiserror::Error)]
    #[error("custom upstream failure {0}")]
    struct Custom(u16);

    #[test]
    fn backing_error_round_trips_through_downcast() {
        let err = VirtualStoreError::backing(Custom(403));
        assert_eq!(err.to_string(), "custom upstream failure 403");
        let src = err.backing_source().expect("backing source");
        assert_eq!(src.downcast_ref::<Custom>().map(|c| c.0), Some(403));
        assert!(
            VirtualStoreError::Forbidden("x".into())
                .backing_source()
                .is_none()
        );
    }
}
