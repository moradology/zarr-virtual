//! Explicit configuration replacing process-wide environment variables.

/// Default cap on a single decompressed Icechunk metadata file (snapshot / manifest / repo).
pub const DEFAULT_MAX_MANIFEST_BYTES: usize = 32 * 1024 * 1024;
/// Default cap on a Kerchunk v1 JSON manifest.
pub const DEFAULT_MAX_KERCHUNK_MANIFEST_BYTES: usize = 128 * 1024 * 1024;
/// Default cap on a single virtual chunk read or whole-object fetch.
pub const DEFAULT_MAX_CHUNK_BYTES: usize = 128 * 1024 * 1024;
/// Default number of parsed Icechunk manifests kept in memory.
pub const DEFAULT_MAX_CACHED_MANIFESTS: usize = 256;

/// Policy knobs shared by [`IcechunkStore`](crate::IcechunkStore) and
/// [`KerchunkStore`](crate::KerchunkStore).
///
/// Construct with [`VirtualStoreConfig::default`] and override fields with the `with_*` builders.
///
/// ```
/// use zarr_virtual::VirtualStoreConfig;
///
/// let cfg = VirtualStoreConfig::default()
///     .with_max_manifest_bytes(8 * 1024 * 1024)
///     .with_allowed_url_prefixes(["https://data.example.com/", "s3://my-bucket"]);
/// assert_eq!(cfg.max_manifest_bytes, 8 * 1024 * 1024);
/// assert!(cfg.allowed_url_prefixes.is_some());
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct VirtualStoreConfig {
    /// Maximum decompressed size of one Icechunk snapshot / manifest / repo file.
    pub max_manifest_bytes: usize,
    /// Maximum size of a Kerchunk v1 JSON manifest.
    pub max_kerchunk_manifest_bytes: usize,
    /// Maximum bytes for a single virtual chunk range or whole-object fetch.
    pub max_chunk_bytes: usize,
    /// Maximum number of parsed Icechunk manifests retained (FIFO eviction).
    pub max_cached_manifests: usize,
    /// When `Some`, every external (virtual) URI a manifest resolves to must match one of these
    /// prefixes at a clean boundary (`s3://bucket` never matches `s3://bucket-other/…`).
    /// `None` disables the allowlist (the remote-to-local SSRF guard still applies).
    pub allowed_url_prefixes: Option<Vec<String>>,
}

impl Default for VirtualStoreConfig {
    fn default() -> Self {
        Self {
            max_manifest_bytes: DEFAULT_MAX_MANIFEST_BYTES,
            max_kerchunk_manifest_bytes: DEFAULT_MAX_KERCHUNK_MANIFEST_BYTES,
            max_chunk_bytes: DEFAULT_MAX_CHUNK_BYTES,
            max_cached_manifests: DEFAULT_MAX_CACHED_MANIFESTS,
            allowed_url_prefixes: None,
        }
    }
}

impl VirtualStoreConfig {
    /// Set [`Self::max_manifest_bytes`].
    #[must_use]
    pub fn with_max_manifest_bytes(mut self, bytes: usize) -> Self {
        self.max_manifest_bytes = bytes;
        self
    }

    /// Set [`Self::max_kerchunk_manifest_bytes`].
    #[must_use]
    pub fn with_max_kerchunk_manifest_bytes(mut self, bytes: usize) -> Self {
        self.max_kerchunk_manifest_bytes = bytes;
        self
    }

    /// Set [`Self::max_chunk_bytes`].
    #[must_use]
    pub fn with_max_chunk_bytes(mut self, bytes: usize) -> Self {
        self.max_chunk_bytes = bytes;
        self
    }

    /// Set [`Self::max_cached_manifests`] (minimum one).
    #[must_use]
    pub fn with_max_cached_manifests(mut self, count: usize) -> Self {
        self.max_cached_manifests = count.max(1);
        self
    }

    /// Restrict external URIs to the given prefixes.
    #[must_use]
    pub fn with_allowed_url_prefixes<I, S>(mut self, prefixes: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allowed_url_prefixes = Some(prefixes.into_iter().map(Into::into).collect());
        self
    }
}
