//! The single error type shared by every store, resolver, and manifest parser in this crate.

use std::fmt;

/// Broad category of an [`Error`], in the style of [`std::io::ErrorKind`].
///
/// Match on this rather than on message text. New kinds may be added in minor releases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Metadata, a manifest, or a binary repository object is malformed (bad JSON, a missing or
    /// mistyped field, a corrupt FlatBuffer, an undecodable payload).
    InvalidMetadata,
    /// The input uses a format version or feature this crate does not implement, or the store
    /// does not support the requested operation (for example prefix listing over plain HTTP).
    Unsupported,
    /// The store root holds no Zarr hierarchy.
    NotAZarrStore,
    /// A required object (snapshot, ref, manifest, group) does not exist.
    ///
    /// A *chunk* that does not exist is not an error: reads return `Ok(None)` for holes.
    NotFound,
    /// A caller-supplied argument is invalid: a malformed ref name or snapshot id, a byte range
    /// that overflows `u64` or falls outside the object, a bad URL prefix.
    InvalidInput,
    /// A target was refused by the endpoint policy or a repository's virtual chunk containers.
    Forbidden,
    /// A configured size or count limit ([`ReadLimits`](crate::ReadLimits)) was exceeded.
    LimitExceeded,
    /// The source object changed between reads (an `if_match` validator no longer matches).
    SourceChanged,
    /// The backing transport failed, returned a truncated response, or a manifest references a
    /// target object that does not exist. [`std::error::Error::source`] carries the transport's
    /// own error when there is one.
    Backend,
}

impl ErrorKind {
    fn describe(self) -> &'static str {
        match self {
            Self::InvalidMetadata => "invalid metadata",
            Self::Unsupported => "unsupported",
            Self::NotAZarrStore => "not a Zarr store",
            Self::NotFound => "not found",
            Self::InvalidInput => "invalid input",
            Self::Forbidden => "forbidden",
            Self::LimitExceeded => "limit exceeded",
            Self::SourceChanged => "source changed",
            Self::Backend => "backend error",
        }
    }
}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.describe())
    }
}

type Source = Box<dyn std::error::Error + Send + Sync + 'static>;

struct Inner {
    kind: ErrorKind,
    key: Option<String>,
    message: String,
    limit: Option<(u64, u64)>,
    source: Option<Source>,
}

/// Anything that can go wrong parsing a manifest, resolving a chunk, or reading bytes through a
/// [`Store`](crate::Store).
///
/// The error is opaque: inspect it with [`Self::kind`] and [`Self::key`]. Its `Display` output
/// never repeats [`source`](std::error::Error::source), so error-chain printers (`anyhow`,
/// `eyre`) show each message once. A transport's own error round-trips through
/// [`Self::backend`] and can be recovered with `source()?.downcast_ref()`.
pub struct Error {
    inner: Box<Inner>,
}

impl Error {
    /// A new error of `kind` with a human-readable `message`.
    ///
    /// Transport authors use this for the kinds their [`Store`](crate::Store) is expected to
    /// report: [`ErrorKind::SourceChanged`] on an `if_match` mismatch,
    /// [`ErrorKind::LimitExceeded`] when a response would exceed `max_bytes`, and
    /// [`ErrorKind::InvalidInput`] for a range past the end of the object.
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            inner: Box::new(Inner {
                kind,
                key: None,
                message: message.into(),
                limit: None,
                source: None,
            }),
        }
    }

    /// A [`ErrorKind::LimitExceeded`] error recording structured `(observed, cap)` figures
    /// retrievable via [`Self::limit_exceeded`].
    ///
    /// Transport implementations can use this when a response or object exceeds
    /// [`GetOptions::max_bytes`](crate::GetOptions::max_bytes) so callers do not have to parse
    /// numeric limits out of [`Self::message`].
    pub fn new_limit(what: &str, observed: u64, cap: u64) -> Self {
        let mut err = Self::new(
            ErrorKind::LimitExceeded,
            format!("{what} ({observed}) exceeds the configured limit ({cap})"),
        );
        err.inner.limit = Some((observed, cap));
        err
    }

    /// Wrap a transport error raised while reading `key` (kind [`ErrorKind::Backend`]).
    ///
    /// ```
    /// use zarr_virtual::{Error, ErrorKind};
    ///
    /// #[derive(Debug)]
    /// struct Http(u16);
    /// impl std::fmt::Display for Http {
    ///     fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    ///         write!(f, "HTTP {}", self.0)
    ///     }
    /// }
    /// impl std::error::Error for Http {}
    ///
    /// let err = Error::backend("temp/0.0", Http(403));
    /// assert_eq!(err.kind(), ErrorKind::Backend);
    /// assert_eq!(err.key(), Some("temp/0.0"));
    /// let src = std::error::Error::source(&err).unwrap();
    /// assert_eq!(src.downcast_ref::<Http>().map(|h| h.0), Some(403));
    /// assert!(!err.to_string().contains("HTTP 403"));
    /// ```
    pub fn backend(
        key: impl Into<String>,
        source: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::new(ErrorKind::Backend, "transport failure")
            .with_key(key)
            .with_source(source)
    }

    pub(crate) fn with_source(
        mut self,
        source: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        self.inner.source = Some(Box::new(source));
        self
    }

    /// Attach the key (or URI) the error concerns, replacing any previous one.
    #[must_use]
    pub fn with_key(mut self, key: impl Into<String>) -> Self {
        self.inner.key = Some(key.into());
        self
    }

    /// The broad category of this error.
    #[inline]
    pub fn kind(&self) -> ErrorKind {
        self.inner.kind
    }

    /// The store key or URI this error concerns, when known.
    #[inline]
    pub fn key(&self) -> Option<&str> {
        self.inner.key.as_deref()
    }

    /// The human-readable message, without the key or source.
    #[inline]
    pub fn message(&self) -> &str {
        &self.inner.message
    }

    /// Structured `(observed, cap)` figures for an [`ErrorKind::LimitExceeded`] error constructed
    /// with [`Self::new_limit`], or `None` otherwise.
    #[inline]
    pub fn limit_exceeded(&self) -> Option<(u64, u64)> {
        self.inner.limit
    }

    /// Attach `key` only when no key has been recorded yet.
    /// `Error` is not `Clone`; rebuild the observable parts (kind, key, message, limit).
    #[cfg(feature = "icechunk")]
    pub(crate) fn replay(&self) -> Self {
        Self {
            inner: Box::new(Inner {
                kind: self.inner.kind,
                key: self.inner.key.clone(),
                message: self.inner.message.clone(),
                limit: self.inner.limit,
                source: None,
            }),
        }
    }

    pub(crate) fn or_key(mut self, key: &str) -> Self {
        if self.inner.key.is_none() {
            self.inner.key = Some(key.to_string());
        }
        self
    }

    pub(crate) fn invalid_metadata(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::InvalidMetadata, message)
    }

    #[cfg_attr(not(feature = "icechunk"), allow(dead_code))]
    pub(crate) fn unsupported(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Unsupported, message)
    }

    pub(crate) fn invalid_input(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::InvalidInput, message)
    }

    #[cfg_attr(not(feature = "icechunk"), allow(dead_code))]
    pub(crate) fn not_found(key: impl Into<String>) -> Self {
        Self::new(ErrorKind::NotFound, "object not found").with_key(key)
    }

    pub(crate) fn forbidden(target: &str, reason: impl Into<String>) -> Self {
        Self::new(ErrorKind::Forbidden, reason).with_key(target)
    }

    pub(crate) fn limit(what: &str, observed: u64, cap: u64) -> Self {
        Self::new_limit(what, observed, cap)
    }
}

impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut d = f.debug_struct("Error");
        d.field("kind", &self.inner.kind);
        if let Some(key) = &self.inner.key {
            d.field("key", key);
        }
        d.field("message", &self.inner.message);
        if let Some((observed, cap)) = self.inner.limit {
            d.field("observed", &observed).field("cap", &cap);
        }
        if let Some(src) = &self.inner.source {
            d.field("source", src);
        }
        d.finish()
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.inner.kind, self.inner.message)?;
        if let Some(key) = &self.inner.key {
            write!(f, " (at {key:?})")?;
        }
        Ok(())
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.inner
            .source
            .as_deref()
            .map(|e| e as &(dyn std::error::Error + 'static))
    }
}

impl From<serde_json::Error> for Error {
    fn from(err: serde_json::Error) -> Self {
        Self::invalid_metadata("invalid JSON").with_source(err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct Custom(u16);
    impl fmt::Display for Custom {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "custom upstream failure {}", self.0)
        }
    }
    impl std::error::Error for Custom {}

    #[test]
    fn backend_error_round_trips_through_downcast_without_repeating_source() {
        let err = Error::backend("a/0", Custom(403));
        assert_eq!(err.kind(), ErrorKind::Backend);
        assert_eq!(err.key(), Some("a/0"));
        let shown = err.to_string();
        assert!(!shown.contains("403"), "{shown}");
        let src = std::error::Error::source(&err).expect("backend source");
        assert_eq!(src.downcast_ref::<Custom>().map(|c| c.0), Some(403));
        assert!(std::error::Error::source(&Error::forbidden("x", "denied")).is_none());
    }

    #[test]
    fn json_error_preserves_source_without_repeating_it() {
        use std::error::Error as _;

        let json = serde_json::from_str::<serde_json::Value>("[\n  ?]").unwrap_err();
        let err = Error::from(json);
        assert_eq!(err.kind(), ErrorKind::InvalidMetadata);
        let source = err
            .source()
            .and_then(|s| s.downcast_ref::<serde_json::Error>())
            .expect("JSON source");
        assert_eq!((source.line(), source.column()), (2, 3));
        assert!(source.is_syntax());
        assert_eq!(err.to_string(), "invalid metadata: invalid JSON");
    }

    #[test]
    fn limit_error_exposes_structured_figures() {
        let err = Error::new_limit("chunk bytes", 2048, 1024).with_key("a/0");
        assert_eq!(err.kind(), ErrorKind::LimitExceeded);
        assert_eq!(err.key(), Some("a/0"));
        assert_eq!(err.limit_exceeded(), Some((2048, 1024)));
        assert_eq!(Error::invalid_input("bad").limit_exceeded(), None);
    }

    #[test]
    fn error_is_send_sync_and_keys_compose() {
        fn assert_send_sync<T: Send + Sync + 'static>() {}
        assert_send_sync::<Error>();
        let err = Error::invalid_input("bad").or_key("k").or_key("ignored");
        assert_eq!(err.key(), Some("k"));
        assert_eq!(err.with_key("z").key(), Some("z"));
    }
}
