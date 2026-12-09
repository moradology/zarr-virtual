//! Explicit configuration replacing process-wide environment variables.

use crate::error::VirtualStoreError;

/// Default cap on a single decompressed Icechunk metadata file (snapshot / manifest / repo).
pub const DEFAULT_MAX_MANIFEST_BYTES: usize = 32 * 1024 * 1024;
/// Default cap on a Kerchunk v1 JSON manifest.
pub const DEFAULT_MAX_KERCHUNK_MANIFEST_BYTES: usize = 128 * 1024 * 1024;
/// Default cap on a single virtual chunk read or whole-object fetch.
pub const DEFAULT_MAX_CHUNK_BYTES: usize = 128 * 1024 * 1024;
/// Default number of parsed Icechunk manifests kept in memory.
pub const DEFAULT_MAX_CACHED_MANIFESTS: usize = 256;
/// Default cap on a single Kerchunk target URI after `{{template}}` expansion.
pub const DEFAULT_MAX_KERCHUNK_TARGET_URI_BYTES: usize = 64 * 1024;
/// Default cumulative cap on bytes produced by Kerchunk `{{template}}` expansion across a manifest.
pub const DEFAULT_MAX_KERCHUNK_EXPANDED_BYTES: usize = 512 * 1024 * 1024;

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
    /// `None` disables the allowlist (the remote-to-local SSRF guard and
    /// [`Self::deny_private_network_targets`] still apply).
    pub allowed_url_prefixes: Option<Vec<String>>,
    /// When `true` (the default), remote target URIs whose host is a loopback, private,
    /// link-local, CGNAT, multicast or unspecified IP literal (in any IPv4 spelling a WHATWG URL
    /// parser accepts), `localhost`, or a well-known cloud metadata hostname are refused unless
    /// they match an explicit [`Self::allowed_url_prefixes`] entry. See
    /// [`crate::policy::authorize_endpoint`].
    pub deny_private_network_targets: bool,
    /// When `Some`, local (non-remote) target paths must live under one of these roots, matched at
    /// a clean path boundary. `None` allows any traversal-free local path for local-origin stores.
    pub local_target_roots: Option<Vec<String>>,
    /// Maximum length of one Kerchunk target URI after `{{template}}` expansion.
    pub max_kerchunk_target_uri_bytes: usize,
    /// Maximum total bytes produced by `{{template}}` expansion across one Kerchunk manifest.
    pub max_kerchunk_expanded_bytes: usize,
}

impl Default for VirtualStoreConfig {
    fn default() -> Self {
        Self {
            max_manifest_bytes: DEFAULT_MAX_MANIFEST_BYTES,
            max_kerchunk_manifest_bytes: DEFAULT_MAX_KERCHUNK_MANIFEST_BYTES,
            max_chunk_bytes: DEFAULT_MAX_CHUNK_BYTES,
            max_cached_manifests: DEFAULT_MAX_CACHED_MANIFESTS,
            allowed_url_prefixes: None,
            deny_private_network_targets: true,
            local_target_roots: None,
            max_kerchunk_target_uri_bytes: DEFAULT_MAX_KERCHUNK_TARGET_URI_BYTES,
            max_kerchunk_expanded_bytes: DEFAULT_MAX_KERCHUNK_EXPANDED_BYTES,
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

    /// Set [`Self::deny_private_network_targets`].
    #[must_use]
    pub fn with_deny_private_network_targets(mut self, deny: bool) -> Self {
        self.deny_private_network_targets = deny;
        self
    }

    /// Confine local target paths to the given roots (see [`Self::local_target_roots`]).
    #[must_use]
    pub fn with_local_target_roots<I, S>(mut self, roots: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.local_target_roots = Some(roots.into_iter().map(Into::into).collect());
        self
    }

    /// Set [`Self::max_kerchunk_target_uri_bytes`].
    #[must_use]
    pub fn with_max_kerchunk_target_uri_bytes(mut self, bytes: usize) -> Self {
        self.max_kerchunk_target_uri_bytes = bytes;
        self
    }

    /// Set [`Self::max_kerchunk_expanded_bytes`].
    #[must_use]
    pub fn with_max_kerchunk_expanded_bytes(mut self, bytes: usize) -> Self {
        self.max_kerchunk_expanded_bytes = bytes;
        self
    }

    /// Authorize an external `uri` under this policy for a store whose origin is remote
    /// (`remote_origin = true`) or local. Shorthand for [`crate::policy::authorize_endpoint`].
    pub fn authorize_endpoint(
        &self,
        remote_origin: bool,
        uri: &str,
    ) -> Result<(), VirtualStoreError> {
        crate::policy::authorize_endpoint(self, remote_origin, uri)
    }
}
