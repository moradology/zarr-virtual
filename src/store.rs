//! Core async store and virtual chunk resolution traits.
//!
//! The crate performs no I/O itself: all bytes arrive through a caller-provided [`ZarrStore`].
//! On native targets the returned futures are `Send`; on `wasm32` they are relaxed so
//! single-threaded `fetch`-based stores work unchanged.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use futures_util::stream::{self, StreamExt};

use crate::config::DEFAULT_MAX_CHUNK_BYTES;
use crate::error::VirtualStoreError;
use crate::uri::is_remote_uri;

/// Marker trait requiring `Send` on native targets and relaxed on single-threaded `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub trait MaybeSend: Send {}
#[cfg(not(target_arch = "wasm32"))]
impl<T: Send + ?Sized> MaybeSend for T {}
/// Marker trait requiring `Send` on native targets and relaxed on single-threaded `wasm32`.
#[cfg(target_arch = "wasm32")]
pub trait MaybeSend {}
#[cfg(target_arch = "wasm32")]
impl<T: ?Sized> MaybeSend for T {}

/// Marker trait requiring `Sync` on native targets and relaxed on single-threaded `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub trait MaybeSync: Sync {}
#[cfg(not(target_arch = "wasm32"))]
impl<T: Sync + ?Sized> MaybeSync for T {}
/// Marker trait requiring `Sync` on native targets and relaxed on single-threaded `wasm32`.
#[cfg(target_arch = "wasm32")]
pub trait MaybeSync {}
#[cfg(target_arch = "wasm32")]
impl<T: ?Sized> MaybeSync for T {}

/// Boxed future type for object-safe async traits (`Send` on native, unconstrained on `wasm32`).
#[cfg(not(target_arch = "wasm32"))]
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
/// Boxed future type for object-safe async traits (`Send` on native, unconstrained on `wasm32`).
#[cfg(target_arch = "wasm32")]
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

/// Returns `true` if `uri` is NOT an explicit remote protocol URI (`http(s)://`, `s3://`, `gs://`,
/// `az://`, `abfs(s)://`, `/vsicurl/http(s)://`, `/vsis3/`, …): that is `file://`, bare
/// filesystem paths, relative paths, or unknown schemes such as `ftp://`.
///
/// Remote manifests must never resolve targets pointing at local files.
pub fn is_local_or_non_remote_uri(uri: &str) -> bool {
    !is_remote_uri(uri)
}

/// Suffix byte payload paired with the total object size in bytes.
pub type SuffixWithSize = (Vec<u8>, u64);
/// Byte range payload paired with an optional object revision validator.
pub type RangeWithValidator = (Vec<u8>, Option<String>);
/// Suffix byte payload paired with total object size and an optional object revision validator.
pub type SuffixWithSizeAndValidator = (Vec<u8>, u64, Option<String>);

/// Resolved backing location of a logical Zarr chunk key (or shard object).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkLocation {
    /// Normal Zarr store key relative to the store root.
    StoreKey(String),
    /// Inline bytes embedded directly inside a manifest (`base64:` / small literal strings).
    Inline(Vec<u8>),
    /// Byte slice `[offset .. offset + length)` inside an external URI or local path.
    ByteRange {
        /// Interned target URI.
        uri: Arc<str>,
        /// Start offset in bytes.
        offset: u64,
        /// Length in bytes.
        length: u64,
    },
    /// Entire external object (`[uri]` reference in Kerchunk v1).
    WholeObject {
        /// Interned target URI.
        uri: Arc<str>,
    },
}

/// Async resolver translating logical Zarr keys (e.g. `"temp/0.0"` or `"0/c/0/0"`) into
/// [`ChunkLocation`]s.
pub trait VirtualChunkResolver: MaybeSend + MaybeSync {
    /// Resolve one logical key. `Ok(None)` means the chunk is absent (a hole / fill value).
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<ChunkLocation>, VirtualStoreError>>;

    /// Batch resolution hook allowing stores (e.g. Icechunk) to deduplicate manifest reads across
    /// all keys in a single window fetch. Results are returned in `keys` order.
    fn resolve_chunks<'a>(
        &'a self,
        keys: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Option<ChunkLocation>>, VirtualStoreError>> {
        Box::pin(async move {
            let fetched: Vec<Result<(usize, Option<ChunkLocation>), VirtualStoreError>> =
                stream::iter(0..keys.len())
                    .map(|slot| async move {
                        let loc = self.resolve_chunk(&keys[slot]).await?;
                        Ok((slot, loc))
                    })
                    .buffer_unordered(16)
                    .collect()
                    .await;
            let mut out = vec![None; keys.len()];
            for item in fetched {
                let (slot, loc) = item?;
                out[slot] = loc;
            }
            Ok(out)
        })
    }
}

/// Return `offset + len`, or an [`VirtualStoreError::InvalidRange`] error for `key`.
pub(crate) fn checked_range_end(
    key: &str,
    offset: u64,
    len: u64,
) -> Result<u64, VirtualStoreError> {
    offset
        .checked_add(len)
        .ok_or_else(|| VirtualStoreError::InvalidRange {
            chunk_key: key.to_string(),
            detail: format!("range {offset}+{len} overflows u64"),
        })
}

fn checked_spans(key: &str, ranges: &[(u64, u64)]) -> Result<Vec<(u64, u64)>, VirtualStoreError> {
    let mut spans = Vec::with_capacity(ranges.len());
    for &(offset, len) in ranges {
        spans.push((offset, checked_range_end(key, offset, len)?));
    }
    Ok(spans)
}

async fn fetch_spans_buffered<'a, F>(
    spans: Vec<(u64, u64)>,
    fetch: F,
) -> Result<Vec<Option<Vec<u8>>>, VirtualStoreError>
where
    F: FnMut((u64, u64)) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>>,
{
    const DEFAULT_RANGE_CONCURRENCY: usize = 4;
    let len = spans.len();
    let mut results = stream::iter(spans)
        .map(fetch)
        .buffered(DEFAULT_RANGE_CONCURRENCY);
    let mut out = Vec::with_capacity(len);
    while let Some(res) = results.next().await {
        out.push(res?);
    }
    Ok(out)
}

/// Suffix slice returned by [`ZarrStore::get_shard_index_tail`], covering `[start..total_size)`
/// where the last `index_bytes` hold the encoded shard index and any leading bytes are
/// speculatively fetched shard payload bytes, paired with an optional object revision validator
/// (e.g. HTTP `ETag`) captured atomically with the index.
#[derive(Debug, Clone)]
pub struct ShardIndexTail {
    /// Raw tail bytes.
    pub raw: Vec<u8>,
    /// Absolute offset of `raw[0]` within the object.
    pub start: u64,
    /// Total object size in bytes.
    pub total_size: u64,
    /// Optional revision validator.
    pub validator: Option<String>,
}

/// Minimal async key-value store abstraction for Zarr metadata and chunk reads.
///
/// This crate does not own HTTP/S3/GCS/Azure transport: callers implement this trait over their
/// own client (`fetch` in the browser, `reqwest`, an object-store SDK, the filesystem, …), or use
/// [`MemoryStore`](crate::MemoryStore) for tests. Only [`Self::get`] is required.
pub trait ZarrStore: MaybeSend + MaybeSync {
    /// Fetch raw bytes at `key` (relative to the store root, forward-slash separated, no leading
    /// `/`). Returns `Ok(None)` when the key does not exist.
    fn get<'a>(&'a self, key: &'a str)
    -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>>;

    /// Fetch raw bytes for an already-resolved [`ChunkLocation::StoreKey`] without re-running
    /// [`VirtualChunkResolver`] lookup.
    ///
    /// Default delegates to [`Self::get`]; virtual wrappers override this to read directly from
    /// their backing store so `A -> StoreKey("B")` does not re-resolve `B` through the manifest.
    fn get_resolved_store_key<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
        self.get(key)
    }

    /// Fetch half-open byte range `[start..end)` of `key`. Default falls back to `get(key)` and
    /// slices.
    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
        Box::pin(async move {
            let Some(all) = self.get(key).await? else {
                return Ok(None);
            };
            let s = usize::try_from(start).unwrap_or(all.len());
            let e = usize::try_from(end).unwrap_or(all.len());
            if s > e || e > all.len() {
                return Err(VirtualStoreError::Io {
                    key: key.to_string(),
                    message: format!("range {start}..{end} out of bounds for len {}", all.len()),
                });
            }
            Ok(Some(all[s..e].to_vec()))
        })
    }

    /// Fetch byte range `[start..end)` of `key`, optionally returning an object revision
    /// validator captured alongside the bytes. Default delegates to [`Self::get_range`].
    fn get_range_with_validator<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<RangeWithValidator>, VirtualStoreError>> {
        Box::pin(async move { Ok(self.get_range(key, start, end).await?.map(|b| (b, None))) })
    }

    /// Fetch byte range `[start..end)` of `key`, verifying that the backing object still matches
    /// `validator` when supported and returning [`VirtualStoreError::SourceChanged`] on mismatch.
    fn get_range_validated<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
        _validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
        self.get_range(key, start, end)
    }

    /// Return the byte length of `key`, or `Ok(None)` if missing.
    fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, VirtualStoreError>> {
        Box::pin(async move { Ok(self.get(key).await?.map(|b| b.len() as u64)) })
    }

    /// Fetch the last `suffix_bytes` of `key` AND return `(bytes, total_size)` in a single
    /// round-trip when supported (e.g. HTTP `Range: bytes=-N` + `Content-Range`).
    fn get_suffix_with_size<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<SuffixWithSize>, VirtualStoreError>> {
        Box::pin(async move {
            let Some(total_size) = self.size(key).await? else {
                return Ok(None);
            };
            let start = total_size.saturating_sub(suffix_bytes);
            let Some(raw) = self.get_range(key, start, total_size).await? else {
                return Ok(None);
            };
            Ok(Some((raw, total_size)))
        })
    }

    /// Like [`Self::get_suffix_with_size`] with an optional revision validator.
    fn get_suffix_with_size_and_validator<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<SuffixWithSizeAndValidator>, VirtualStoreError>> {
        Box::pin(async move {
            Ok(self
                .get_suffix_with_size(key, suffix_bytes)
                .await?
                .map(|(raw, total_size)| (raw, total_size, None)))
        })
    }

    /// Fetch the trailing shard index (`index_bytes`) of a sharded Zarr chunk together with an
    /// optional validator captured atomically with it. The hint arguments let remote backends
    /// speculatively over-fetch payload bytes; the default fetches exactly `index_bytes`.
    fn get_shard_index_tail<'a>(
        &'a self,
        key: &'a str,
        index_bytes: u64,
        _demanded_chunks: usize,
        _total_inner_chunks: usize,
        _uncompressed_shard_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<ShardIndexTail>, VirtualStoreError>> {
        Box::pin(async move {
            let Some((raw, total_size, validator)) = self
                .get_suffix_with_size_and_validator(key, index_bytes)
                .await?
            else {
                return Ok(None);
            };
            let start = total_size.saturating_sub(raw.len() as u64);
            Ok(Some(ShardIndexTail {
                raw,
                start,
                total_size,
                validator,
            }))
        })
    }

    /// Fetch multiple `(offset, length)` byte ranges from a single store `key` in caller order.
    /// Remote backends override this to coalesce adjacent reads into fewer requests.
    fn get_ranges_for_key<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, VirtualStoreError>> {
        Box::pin(async move {
            let spans = checked_spans(key, ranges)?;
            fetch_spans_buffered(spans, |(offset, end)| self.get_range(key, offset, end)).await
        })
    }

    /// Validator-aware variant of [`Self::get_ranges_for_key`].
    fn get_ranges_for_key_validated<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, VirtualStoreError>> {
        let Some(val) = validator else {
            return self.get_ranges_for_key(key, ranges);
        };
        Box::pin(async move {
            let spans = checked_spans(key, ranges)?;
            fetch_spans_buffered(spans, |(offset, end)| {
                self.get_range_validated(key, offset, end, Some(val))
            })
            .await
        })
    }

    /// List immediate child directory/node names under `prefix` (empty string `""` for the store
    /// root). Returns `Ok(None)` when the backend does not support directory listing.
    fn list_dir<'a>(
        &'a self,
        _prefix: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, VirtualStoreError>> {
        Box::pin(async { Ok(None) })
    }

    /// List object names (relative to `prefix`, sorted lexicographically, capped at `max_keys`)
    /// including leaf objects (used for Icechunk branch resolution under `refs/branch.<name>/`).
    /// Returns `Ok(None)` when unsupported.
    fn list_prefix_objects<'a>(
        &'a self,
        _prefix: &'a str,
        _max_keys: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, VirtualStoreError>> {
        Box::pin(async { Ok(None) })
    }

    /// Optional resolver for virtual stores (Kerchunk, Icechunk) translating logical chunk keys
    /// to inline bytes, store keys, or external byte ranges.
    fn virtual_resolver(&self) -> Option<&dyn VirtualChunkResolver> {
        None
    }

    /// Fetch `key` but fail with [`VirtualStoreError::CapExceeded`] when the object is larger than
    /// `max_bytes`.
    ///
    /// Used for Icechunk snapshot / manifest / repo objects and whole-object virtual reads, so a
    /// hostile repository cannot make the reader buffer arbitrarily large objects. The default
    /// implementation fetches with [`Self::get`] and checks afterwards; network adapters should
    /// override it to refuse early (e.g. from `Content-Length`) or abort the transfer once more
    /// than `max_bytes` have arrived.
    fn get_bounded<'a>(
        &'a self,
        key: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
        Box::pin(async move {
            match self.get(key).await? {
                Some(bytes) if bytes.len() > max_bytes => Err(VirtualStoreError::CapExceeded {
                    kind: "object_bytes",
                    computed: bytes.len(),
                    cap: max_bytes,
                }),
                other => Ok(other),
            }
        })
    }

    /// Whether this store came from a non-local origin (`http://`, `s3://`, etc.). Remote stores
    /// refuse manifest targets that resolve to local files.
    ///
    /// Adapters over a network transport should return `true`: the default `false` means "local
    /// origin", under which manifests may name local paths.
    fn is_remote_store(&self) -> bool {
        false
    }

    /// Maximum bytes accepted for a single virtual chunk read or whole-object fetch.
    fn max_chunk_bytes(&self) -> usize {
        DEFAULT_MAX_CHUNK_BYTES
    }

    /// Pre-flight SSRF & allowlist check for an external URI resolved from a virtual manifest.
    ///
    /// The default applies [`crate::policy::check_origin`]: empty targets and control characters
    /// are refused, and remote stores refuse local / non-remote targets. Config-aware stores
    /// ([`KerchunkStore`](crate::KerchunkStore), [`IcechunkStore`](crate::IcechunkStore)) layer
    /// [`crate::policy::authorize_endpoint`] on top. Adapters that follow HTTP redirects must
    /// authorize each hop (see [`crate::policy::authorize_redirect`]).
    fn check_external_uri(&self, uri: &str) -> Result<(), VirtualStoreError> {
        crate::policy::check_origin(self.is_remote_store(), uri)
    }

    /// Fetch multiple `(offset, length)` byte ranges from an external `uri` in caller order.
    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, VirtualStoreError>> {
        Box::pin(async move {
            self.check_external_uri(uri)?;
            let mut out = Vec::with_capacity(ranges.len());
            for &(offset, len) in ranges {
                let end = checked_range_end(uri, offset, len)?;
                out.push(self.get_range(uri, offset, end).await?);
            }
            Ok(out)
        })
    }

    /// Fetch an entire external object `uri` up to `max_bytes`.
    fn get_external_object<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
        Box::pin(async move {
            self.check_external_uri(uri)?;
            match self.get_bounded(uri, max_bytes).await {
                Err(VirtualStoreError::CapExceeded { computed, cap, .. }) => {
                    Err(VirtualStoreError::ChunkTooLarge {
                        chunk_key: uri.to_string(),
                        bytes: computed,
                        cap,
                    })
                }
                other => other,
            }
        })
    }
}
