//! Virtual chunk-resolution helpers shared by every virtual store.
//!
//! Manifests (Kerchunk JSON, Icechunk, …) resolve a logical chunk key into a [`ChunkLocation`];
//! the helpers here turn a resolved [`ChunkTarget`] into bytes through a backing [`ZarrStore`],
//! batching external range reads per URI and enforcing size caps and SSRF checks.

use std::collections::BTreeMap;
use std::sync::Arc;

use futures_util::stream::{self, StreamExt};

use crate::error::VirtualStoreError;
use crate::store::{
    BoxFuture, ChunkLocation, RangeWithValidator, ShardIndexTail, SuffixWithSize,
    SuffixWithSizeAndValidator, VirtualChunkResolver, ZarrStore, checked_range_end,
};

/// Boundary-aware allowlist prefix match for external (virtual chunk) URIs:
/// - Rejects control characters, `..` path segments, backslashes, and percent-encoded
///   traversal sequences (`%2e`, `%2f`, `%5c`, including double-encoded variants).
/// - Requires `uri` to match `prefix` at a clean boundary (exact match, `prefix` ends with `/`,
///   or the next character in `uri` is `/`, `?`, or `#`), so `s3://bucket` never matches
///   `s3://bucket-other/a.tif`.
pub(crate) fn uri_prefix_matches(prefix: &str, uri: &str) -> bool {
    if prefix.is_empty() || uri.bytes().any(|b| b <= 0x1f || b == 0x7f) {
        return false;
    }
    let is_http = uri.starts_with("http://") || uri.starts_with("https://");
    let inspect = if is_http {
        uri.split(['?', '#']).next().unwrap_or(uri)
    } else {
        uri
    };
    if crate::text::has_encoded_traversal_or_control(inspect, true) {
        return false;
    }
    match uri.strip_prefix(prefix) {
        Some(rest) => {
            rest.is_empty()
                || prefix.ends_with('/')
                || rest.starts_with('/')
                || rest.starts_with('?')
                || rest.starts_with('#')
        }
        None => false,
    }
}

/// Whether `uri` matches at least one of `prefixes` (see [`uri_prefix_matches`]).
pub(crate) fn is_allowed_by_prefixes(prefixes: &[String], uri: &str) -> bool {
    prefixes.iter().any(|p| uri_prefix_matches(p, uri))
}

/// Reject a virtual `offset + length` byte range that overflows `u64`.
fn check_virtual_range(chunk_key: &str, offset: u64, length: u64) -> Result<(), VirtualStoreError> {
    if offset.checked_add(length).is_none() {
        return Err(VirtualStoreError::InvalidRange {
            chunk_key: chunk_key.to_string(),
            detail: format!("virtual byte range {offset}+{length} overflows u64"),
        });
    }
    Ok(())
}

/// Validate a batch of external `(offset, len)` ranges against the per-read cap and `u64`
/// overflow. Shared by every `get_external_ranges` override so no entry point skips the cap.
pub(crate) fn check_external_range_batch(
    cap: usize,
    uri: &str,
    ranges: &[(u64, u64)],
) -> Result<(), VirtualStoreError> {
    for &(offset, len) in ranges {
        if len > cap as u64 {
            return Err(VirtualStoreError::ChunkTooLarge {
                chunk_key: uri.to_string(),
                bytes: usize::try_from(len).unwrap_or(usize::MAX),
                cap,
            });
        }
        check_virtual_range(uri, offset, len)?;
    }
    Ok(())
}

/// Reject an inline payload larger than the per-read cap, so inline and external chunks obey the
/// same [`ZarrStore::max_chunk_bytes`] limit.
fn check_inline_cap(cap: usize, logical_key: &str, len: usize) -> Result<(), VirtualStoreError> {
    if len > cap {
        return Err(VirtualStoreError::ChunkTooLarge {
            chunk_key: logical_key.to_string(),
            bytes: len,
            cap,
        });
    }
    Ok(())
}

/// Construct an error for a virtual chunk reference that exists in the manifest but whose target
/// cannot be read (e.g. HTTP 404, ENOENT, I/O failure, or `Ok(None)` from a backing store).
///
/// Preserves specific upstream/policy error variants (`Forbidden`, `UpstreamRefused`, `UpstreamTimeout`,
/// `ChunkTooLarge`, `CapExceeded`, `UnsupportedOperation`, `Codec`) so HTTP status codes remain
/// accurate, while wrapping missing-target / I/O / upstream failures into a
/// [`VirtualStoreError::UpstreamError`] that names the chunk key, target path/URL, and upstream reason.
pub fn virtual_target_error(
    chunk_key: &str,
    target: &str,
    err: Option<VirtualStoreError>,
) -> VirtualStoreError {
    match err {
        None => VirtualStoreError::UpstreamError {
            key: chunk_key.to_string(),
            detail: format!(
                "virtual chunk target {target:?} not found (missing referenced object)"
            ),
        },
        Some(VirtualStoreError::NotFound { .. }) => VirtualStoreError::UpstreamError {
            key: chunk_key.to_string(),
            detail: format!("virtual chunk target {target:?} not found"),
        },
        Some(VirtualStoreError::Io { message, .. }) => VirtualStoreError::UpstreamError {
            key: chunk_key.to_string(),
            detail: format!("failed to read virtual chunk target {target:?}: {message}"),
        },
        Some(VirtualStoreError::UpstreamError { detail, .. }) => VirtualStoreError::UpstreamError {
            key: chunk_key.to_string(),
            detail: format!("failed to read virtual chunk target {target:?}: {detail}"),
        },
        Some(other) => other,
    }
}

/// Number of chunk keys a reader should pass to [`fetch_chunk_payloads`] per call so raw-byte
/// buffering stays bounded (at most 16 keys and roughly 16 MiB of decoded data per batch) while
/// adjacent ranges still coalesce within each batch.
pub fn chunk_batch_size(concurrency: usize, decoded_bytes: usize) -> usize {
    concurrency
        .clamp(1, 16)
        .min(((16 * 1024 * 1024) / decoded_bytes.max(1)).max(1))
}

/// Fetch raw chunk payloads for `keys` in caller order.
///
/// - **Native fast path:** when `store.virtual_resolver()` is `None`, reads directly via
///   `store.get(key)` with zero `ChunkLocation` allocations or URI grouping.
/// - **Virtual path:** resolves all chunk keys via `VirtualChunkResolver`, satisfies `Inline`
///   payloads immediately, enforces `store.check_external_uri` + `store.max_chunk_bytes()` once
///   per unique URI, and batches `ByteRange` reads per external URI through
///   `store.get_external_ranges` so `the backing store` coalesces adjacent chunks.
pub fn fetch_chunk_payloads<'a>(
    store: &'a dyn ZarrStore,
    keys: &'a [String],
    has_fill: bool,
    max_concurrency: usize,
) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, VirtualStoreError>> {
    Box::pin(async move {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let concurrency = max_concurrency.max(1);
        let cap = store.max_chunk_bytes();

        type SlotChunk = (usize, Option<Vec<u8>>);
        type RangeGroupItem = (usize, u64, u64, String);

        // Zero-overhead native Zarr fast path.
        let Some(resolver) = store.virtual_resolver() else {
            let fetched: Vec<Result<SlotChunk, VirtualStoreError>> = stream::iter(0..keys.len())
                .map(|slot| async move {
                    let key = &keys[slot];
                    let fetched = match store.get_bounded(key, cap).await {
                        Err(VirtualStoreError::CapExceeded { computed, .. }) => {
                            return Err(VirtualStoreError::ChunkTooLarge {
                                chunk_key: key.clone(),
                                bytes: computed,
                                cap,
                            });
                        }
                        other => other?,
                    };
                    let Some(raw) = fetched else {
                        if has_fill {
                            return Ok((slot, None));
                        }
                        return Err(VirtualStoreError::MissingChunk {
                            chunk_key: key.clone(),
                        });
                    };
                    Ok((slot, Some(raw)))
                })
                .buffer_unordered(concurrency)
                .collect()
                .await;
            let mut out = vec![None; keys.len()];
            for item in fetched {
                let (slot, bytes) = item?;
                out[slot] = bytes;
            }
            return Ok(out);
        };

        // Virtual path: resolve chunk locations in one deduplicated batch first.
        let resolved = resolver.resolve_chunks(keys).await?;

        let mut out: Vec<Option<Vec<u8>>> = vec![None; keys.len()];
        let mut store_gets: Vec<(usize, String, String)> = Vec::new();
        let mut whole_gets: Vec<(usize, Arc<str>, String)> = Vec::new();
        let mut range_groups: BTreeMap<Arc<str>, Vec<RangeGroupItem>> = BTreeMap::new();

        for (slot, loc_opt) in resolved.into_iter().enumerate() {
            let orig_key = &keys[slot];
            let Some(loc) = loc_opt else {
                if !has_fill {
                    return Err(VirtualStoreError::MissingChunk {
                        chunk_key: orig_key.clone(),
                    });
                }
                continue;
            };
            match loc {
                ChunkLocation::Inline(bytes) => {
                    check_inline_cap(cap, orig_key, bytes.len())?;
                    out[slot] = Some(bytes);
                }
                ChunkLocation::StoreKey(k) => {
                    store_gets.push((slot, k, orig_key.clone()));
                }
                ChunkLocation::WholeObject { uri } => {
                    store.check_external_uri(&uri)?;
                    whole_gets.push((slot, uri, orig_key.clone()));
                }
                ChunkLocation::ByteRange {
                    uri,
                    offset,
                    length,
                } => {
                    if length > cap as u64 {
                        return Err(VirtualStoreError::ChunkTooLarge {
                            chunk_key: orig_key.clone(),
                            bytes: usize::try_from(length).unwrap_or(usize::MAX),
                            cap,
                        });
                    }
                    check_virtual_range(orig_key, offset, length)?;
                    if length == 0 {
                        // Match single-key reads: an authorized empty range is empty bytes and
                        // never touches the backend.
                        store.check_external_uri(&uri)?;
                        out[slot] = Some(Vec::new());
                        continue;
                    }
                    if !range_groups.contains_key(&uri) {
                        store.check_external_uri(&uri)?;
                    }
                    range_groups.entry(uri).or_default().push((
                        slot,
                        offset,
                        length,
                        orig_key.clone(),
                    ));
                }
            }
        }

        if !store_gets.is_empty() {
            let res: Vec<Result<SlotChunk, VirtualStoreError>> = stream::iter(store_gets)
                .map(|(slot, k, orig_key)| async move {
                    match store.get_resolved_store_key(&k).await {
                        Ok(Some(raw)) => {
                            check_inline_cap(cap, &orig_key, raw.len())?;
                            Ok((slot, Some(raw)))
                        }
                        Ok(None) => {
                            if has_fill {
                                Ok((slot, None))
                            } else {
                                Err(VirtualStoreError::MissingChunk {
                                    chunk_key: orig_key,
                                })
                            }
                        }
                        Err(VirtualStoreError::UpstreamError { key, detail })
                            if key == k && k != orig_key =>
                        {
                            Err(VirtualStoreError::UpstreamError {
                                key: orig_key,
                                detail,
                            })
                        }
                        Err(err) => Err(err),
                    }
                })
                .buffer_unordered(concurrency)
                .collect()
                .await;
            for item in res {
                let (slot, bytes) = item?;
                out[slot] = bytes;
            }
        }

        if !whole_gets.is_empty() {
            let res: Vec<Result<SlotChunk, VirtualStoreError>> = stream::iter(whole_gets)
                .map(|(slot, uri, orig_key)| async move {
                    match store.get_external_object(&uri, cap).await {
                        Ok(Some(raw)) => Ok((slot, Some(raw))),
                        Ok(None) => Err(virtual_target_error(&orig_key, &uri, None)),
                        Err(err) => Err(virtual_target_error(&orig_key, &uri, Some(err))),
                    }
                })
                .buffer_unordered(concurrency)
                .collect()
                .await;
            for item in res {
                let (slot, bytes) = item?;
                out[slot] = bytes;
            }
        }

        if !range_groups.is_empty() {
            let batches: Vec<Result<Vec<SlotChunk>, VirtualStoreError>> =
                stream::iter(range_groups)
                    .map(|(uri, items)| async move {
                        let reqs: Vec<(u64, u64)> =
                            items.iter().map(|&(_, o, l, _)| (o, l)).collect();
                        let payloads = match store.get_external_ranges(&uri, &reqs).await {
                            Ok(p) => p,
                            Err(err) => {
                                let first_key =
                                    items.first().map(|(_, _, _, k)| k.as_str()).unwrap_or("");
                                return Err(virtual_target_error(first_key, &uri, Some(err)));
                            }
                        };
                        if payloads.len() != items.len() {
                            return Err(VirtualStoreError::Io {
                                key: uri.to_string(),
                                message: format!(
                                    "external range fetch returned {} items, expected {}",
                                    payloads.len(),
                                    items.len()
                                ),
                            });
                        }
                        let mut pairs = Vec::with_capacity(items.len());
                        for ((slot, _, _, orig_key), payload_opt) in items.into_iter().zip(payloads)
                        {
                            match payload_opt {
                                Some(bytes) => pairs.push((slot, Some(bytes))),
                                None => {
                                    return Err(virtual_target_error(&orig_key, &uri, None));
                                }
                            }
                        }
                        Ok(pairs)
                    })
                    .buffer_unordered(concurrency)
                    .collect()
                    .await;
            for item in batches {
                for (slot, bytes) in item? {
                    out[slot] = bytes;
                }
            }
        }

        Ok(out)
    })
}

/// Resolved target for single-key [`ZarrStore`] reads through a virtual wrapper.
///
/// Extends [`ChunkLocation`] with [`Self::StoreByteRange`] so stores that pack logical chunks
/// into slices of backing-store keys (such as Icechunk native chunks under `chunks/{id}`) share
/// the same offset-translated range, suffix, shard-tail, and batched-range logic as external
/// virtual chunks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkTarget {
    /// Normal key in the backing store.
    StoreKey(String),
    /// Byte slice `[offset .. offset + length)` inside an immutable backing-store key (such as
    /// content-addressed Icechunk `chunks/{id}` objects). Read helpers treat the slice as
    /// immutable when omitting validator capture on `get_range_with_validator` / suffix reads.
    StoreByteRange {
        /// Backing-store key holding the slice.
        key: String,
        /// Start offset in bytes.
        offset: u64,
        /// Length in bytes.
        length: u64,
    },
    /// Inline bytes embedded directly inside a manifest.
    Inline(Vec<u8>),
    /// Byte slice `[offset .. offset + length)` inside an external URI.
    ExternalByteRange {
        /// Interned target URI.
        uri: Arc<str>,
        /// Start offset in bytes.
        offset: u64,
        /// Length in bytes.
        length: u64,
    },
    /// Entire external object.
    ExternalWholeObject {
        /// Interned target URI.
        uri: Arc<str>,
    },
}

impl From<ChunkLocation> for ChunkTarget {
    fn from(loc: ChunkLocation) -> Self {
        match loc {
            ChunkLocation::StoreKey(k) => Self::StoreKey(k),
            ChunkLocation::Inline(b) => Self::Inline(b),
            ChunkLocation::ByteRange {
                uri,
                offset,
                length,
            } => Self::ExternalByteRange {
                uri,
                offset,
                length,
            },
            ChunkLocation::WholeObject { uri } => Self::ExternalWholeObject { uri },
        }
    }
}

fn translate_slice_range(
    cap: usize,
    logical_key: &str,
    base_offset: u64,
    slice_len: u64,
    start: u64,
    end: u64,
) -> Result<(u64, u64), VirtualStoreError> {
    check_virtual_range(logical_key, base_offset, slice_len)?;
    if start > end || end > slice_len {
        return Err(VirtualStoreError::Io {
            key: logical_key.to_string(),
            message: format!("range {start}..{end} out of bounds for len {slice_len}"),
        });
    }
    let req_len = end - start;
    if req_len > cap as u64 {
        return Err(VirtualStoreError::ChunkTooLarge {
            chunk_key: logical_key.to_string(),
            bytes: usize::try_from(req_len).unwrap_or(usize::MAX),
            cap,
        });
    }
    let abs_start = base_offset + start;
    let abs_end = base_offset + end;
    Ok((abs_start, abs_end))
}

fn translate_slice_ranges(
    cap: usize,
    logical_key: &str,
    base_offset: u64,
    slice_len: u64,
    ranges: &[(u64, u64)],
) -> Result<Vec<(u64, u64)>, VirtualStoreError> {
    let mut out = Vec::with_capacity(ranges.len());
    for &(rel_off, len) in ranges {
        let rel_end = checked_range_end(logical_key, rel_off, len)?;
        let (abs_start, _) =
            translate_slice_range(cap, logical_key, base_offset, slice_len, rel_off, rel_end)?;
        out.push((abs_start, len));
    }
    Ok(out)
}

fn slice_inline(
    logical_key: &str,
    bytes: &[u8],
    start: u64,
    end: u64,
) -> Result<Vec<u8>, VirtualStoreError> {
    let len = bytes.len() as u64;
    if start > end || end > len {
        return Err(VirtualStoreError::Io {
            key: logical_key.to_string(),
            message: format!("range {start}..{end} out of bounds for len {len}"),
        });
    }
    Ok(bytes[start as usize..end as usize].to_vec())
}

fn slice_inline_ranges(
    logical_key: &str,
    bytes: &[u8],
    ranges: &[(u64, u64)],
) -> Result<Vec<Option<Vec<u8>>>, VirtualStoreError> {
    let mut out = Vec::with_capacity(ranges.len());
    for &(off, len) in ranges {
        let end = checked_range_end(logical_key, off, len)?;
        out.push(Some(slice_inline(logical_key, bytes, off, end)?));
    }
    Ok(out)
}

fn validate_range_batch_payloads(
    logical_key: &str,
    target: &str,
    expected_len: usize,
    payloads: Vec<Option<Vec<u8>>>,
) -> Result<Vec<Option<Vec<u8>>>, VirtualStoreError> {
    if payloads.len() != expected_len {
        return Err(VirtualStoreError::Io {
            key: target.to_string(),
            message: format!(
                "external range fetch returned {} items, expected {expected_len}",
                payloads.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(expected_len);
    for payload_opt in payloads {
        match payload_opt {
            Some(bytes) => out.push(Some(bytes)),
            None => return Err(virtual_target_error(logical_key, target, None)),
        }
    }
    Ok(out)
}

/// Non-empty subset of `translated` `(offset, len)` ranges, in order. Empty ranges are served as
/// empty bytes without a backend read, matching single-range reads.
fn nonempty_ranges(translated: &[(u64, u64)]) -> Vec<(u64, u64)> {
    translated.iter().copied().filter(|&(_, l)| l > 0).collect()
}

/// Re-interleave `fetched` payloads for the non-empty ranges with empty payloads for the rest.
fn merge_empty_ranges(
    translated: &[(u64, u64)],
    fetched: Vec<Option<Vec<u8>>>,
) -> Vec<Option<Vec<u8>>> {
    let mut fetched = fetched.into_iter();
    translated
        .iter()
        .map(|&(_, l)| {
            if l == 0 {
                Some(Vec::new())
            } else {
                fetched.next().flatten()
            }
        })
        .collect()
}

async fn fetch_single_external_range(
    outer: &dyn ZarrStore,
    logical_key: &str,
    uri: &str,
    abs_start: u64,
    req_len: u64,
) -> Result<Vec<u8>, VirtualStoreError> {
    outer.check_external_uri(uri)?;
    let cap = outer.max_chunk_bytes();
    if req_len > cap as u64 {
        return Err(VirtualStoreError::ChunkTooLarge {
            chunk_key: logical_key.to_string(),
            bytes: usize::try_from(req_len).unwrap_or(usize::MAX),
            cap,
        });
    }
    check_virtual_range(logical_key, abs_start, req_len)?;
    if req_len == 0 {
        return Ok(Vec::new());
    }
    let payloads = outer
        .get_external_ranges(uri, &[(abs_start, req_len)])
        .await
        .map_err(|err| virtual_target_error(logical_key, uri, Some(err)))?;
    let mut validated = validate_range_batch_payloads(logical_key, uri, 1, payloads)?;
    Ok(validated.pop().flatten().unwrap_or_default())
}

/// Validate `(offset, len)` range spans for `u64` overflow when a key is absent.
pub fn check_ranges_overflow(
    logical_key: &str,
    ranges: &[(u64, u64)],
) -> Result<(), VirtualStoreError> {
    for &(offset, len) in ranges {
        checked_range_end(logical_key, offset, len)?;
    }
    Ok(())
}

/// Shared [`ZarrStore::get`] implementation for a resolved [`ChunkTarget`].
pub async fn fetch_target_get(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
) -> Result<Option<Vec<u8>>, VirtualStoreError> {
    match target {
        ChunkTarget::Inline(bytes) => {
            check_inline_cap(outer.max_chunk_bytes(), logical_key, bytes.len())?;
            Ok(Some(bytes))
        }
        ChunkTarget::StoreKey(k) => inner.get(&k).await,
        ChunkTarget::StoreByteRange {
            key,
            offset,
            length,
        } => {
            let (abs_start, abs_end) = translate_slice_range(
                outer.max_chunk_bytes(),
                logical_key,
                offset,
                length,
                0,
                length,
            )?;
            if length == 0 {
                return Ok(Some(Vec::new()));
            }
            match inner.get_range(&key, abs_start, abs_end).await {
                Ok(Some(raw)) => Ok(Some(raw)),
                Ok(None) => Err(virtual_target_error(logical_key, &key, None)),
                Err(err) => Err(virtual_target_error(logical_key, &key, Some(err))),
            }
        }
        ChunkTarget::ExternalWholeObject { uri } => {
            outer.check_external_uri(&uri)?;
            match outer
                .get_external_object(&uri, outer.max_chunk_bytes())
                .await
            {
                Ok(Some(raw)) => Ok(Some(raw)),
                Ok(None) => Err(virtual_target_error(logical_key, &uri, None)),
                Err(err) => Err(virtual_target_error(logical_key, &uri, Some(err))),
            }
        }
        ChunkTarget::ExternalByteRange {
            uri,
            offset,
            length,
        } => {
            let (abs_start, _) = translate_slice_range(
                outer.max_chunk_bytes(),
                logical_key,
                offset,
                length,
                0,
                length,
            )?;
            Ok(Some(
                fetch_single_external_range(outer, logical_key, &uri, abs_start, length).await?,
            ))
        }
    }
}

/// Shared [`ZarrStore::size`] implementation for a resolved [`ChunkTarget`].
pub async fn fetch_target_size(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
) -> Result<Option<u64>, VirtualStoreError> {
    match target {
        ChunkTarget::Inline(bytes) => Ok(Some(bytes.len() as u64)),
        ChunkTarget::StoreKey(k) => inner.size(&k).await,
        ChunkTarget::StoreByteRange { offset, length, .. } => {
            check_virtual_range(logical_key, offset, length)?;
            Ok(Some(length))
        }
        ChunkTarget::ExternalByteRange {
            uri,
            offset,
            length,
        } => {
            outer.check_external_uri(&uri)?;
            check_virtual_range(logical_key, offset, length)?;
            Ok(Some(length))
        }
        ChunkTarget::ExternalWholeObject { uri } => fetch_target_get(
            outer,
            inner,
            logical_key,
            ChunkTarget::ExternalWholeObject { uri },
        )
        .await
        .map(|opt| opt.map(|b| b.len() as u64)),
    }
}

/// Shared [`ZarrStore::get_range`] implementation for a resolved [`ChunkTarget`].
pub async fn fetch_target_range(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
    start: u64,
    end: u64,
) -> Result<Option<Vec<u8>>, VirtualStoreError> {
    match target {
        ChunkTarget::Inline(bytes) => {
            check_inline_cap(
                outer.max_chunk_bytes(),
                logical_key,
                usize::try_from(end.saturating_sub(start)).unwrap_or(usize::MAX),
            )?;
            Ok(Some(slice_inline(logical_key, &bytes, start, end)?))
        }
        ChunkTarget::StoreKey(k) => inner.get_range(&k, start, end).await,
        ChunkTarget::StoreByteRange {
            key,
            offset,
            length,
        } => {
            let (abs_start, abs_end) = translate_slice_range(
                outer.max_chunk_bytes(),
                logical_key,
                offset,
                length,
                start,
                end,
            )?;
            if abs_start == abs_end {
                return Ok(Some(Vec::new()));
            }
            match inner.get_range(&key, abs_start, abs_end).await {
                Ok(Some(raw)) => Ok(Some(raw)),
                Ok(None) => Err(virtual_target_error(logical_key, &key, None)),
                Err(err) => Err(virtual_target_error(logical_key, &key, Some(err))),
            }
        }
        ChunkTarget::ExternalByteRange {
            uri,
            offset,
            length,
        } => {
            let (abs_start, abs_end) = translate_slice_range(
                outer.max_chunk_bytes(),
                logical_key,
                offset,
                length,
                start,
                end,
            )?;
            Ok(Some(
                fetch_single_external_range(
                    outer,
                    logical_key,
                    &uri,
                    abs_start,
                    abs_end - abs_start,
                )
                .await?,
            ))
        }
        ChunkTarget::ExternalWholeObject { uri } => {
            if start > end {
                return Err(VirtualStoreError::Io {
                    key: logical_key.to_string(),
                    message: format!("invalid byte range {start}..{end}"),
                });
            }
            let req_len = end - start;
            let cap = outer.max_chunk_bytes();
            if req_len > cap as u64 {
                return Err(VirtualStoreError::ChunkTooLarge {
                    chunk_key: logical_key.to_string(),
                    bytes: usize::try_from(req_len).unwrap_or(usize::MAX),
                    cap,
                });
            }
            let Some(all) = fetch_target_get(
                outer,
                inner,
                logical_key,
                ChunkTarget::ExternalWholeObject { uri },
            )
            .await?
            else {
                return Ok(None);
            };
            Ok(Some(slice_inline(logical_key, &all, start, end)?))
        }
    }
}

/// Shared [`ZarrStore::get_range_with_validator`] implementation for a resolved [`ChunkTarget`].
pub async fn fetch_target_range_with_validator(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
    start: u64,
    end: u64,
) -> Result<Option<RangeWithValidator>, VirtualStoreError> {
    match target {
        ChunkTarget::StoreKey(k) => inner.get_range_with_validator(&k, start, end).await,
        other => Ok(
            fetch_target_range(outer, inner, logical_key, other, start, end)
                .await?
                .map(|b| (b, None)),
        ),
    }
}

/// Shared [`ZarrStore::get_range_validated`] implementation for a resolved [`ChunkTarget`].
pub async fn fetch_target_range_validated(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
    start: u64,
    end: u64,
    validator: Option<&str>,
) -> Result<Option<Vec<u8>>, VirtualStoreError> {
    match target {
        ChunkTarget::StoreKey(k) => inner.get_range_validated(&k, start, end, validator).await,
        ChunkTarget::StoreByteRange {
            key,
            offset,
            length,
        } => {
            let (abs_start, abs_end) = translate_slice_range(
                outer.max_chunk_bytes(),
                logical_key,
                offset,
                length,
                start,
                end,
            )?;
            if abs_start == abs_end && validator.is_none() {
                // Same policy as `fetch_target_range`: an empty slice never touches the backend.
                // With a validator the read still goes through so a stale revision is detected.
                return Ok(Some(Vec::new()));
            }
            match inner
                .get_range_validated(&key, abs_start, abs_end, validator)
                .await
            {
                Ok(Some(raw)) => Ok(Some(raw)),
                Ok(None) => Err(virtual_target_error(logical_key, &key, None)),
                Err(err) => Err(virtual_target_error(logical_key, &key, Some(err))),
            }
        }
        other => fetch_target_range(outer, inner, logical_key, other, start, end).await,
    }
}

/// Shared [`ZarrStore::get_suffix_with_size`] implementation for a resolved [`ChunkTarget`].
pub async fn fetch_target_suffix_with_size(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
    suffix_bytes: u64,
) -> Result<Option<SuffixWithSize>, VirtualStoreError> {
    match target {
        ChunkTarget::StoreKey(k) => inner.get_suffix_with_size(&k, suffix_bytes).await,
        ChunkTarget::Inline(bytes) => {
            let total = bytes.len() as u64;
            let start = total.saturating_sub(suffix_bytes) as usize;
            check_inline_cap(outer.max_chunk_bytes(), logical_key, bytes.len() - start)?;
            Ok(Some((bytes[start..].to_vec(), total)))
        }
        ChunkTarget::StoreByteRange { length, .. }
        | ChunkTarget::ExternalByteRange { length, .. } => {
            let rel_start = length.saturating_sub(suffix_bytes);
            let raw =
                fetch_target_range(outer, inner, logical_key, target, rel_start, length).await?;
            Ok(raw.map(|b| (b, length)))
        }
        ChunkTarget::ExternalWholeObject { uri } => {
            let Some(all) = fetch_target_get(
                outer,
                inner,
                logical_key,
                ChunkTarget::ExternalWholeObject { uri },
            )
            .await?
            else {
                return Ok(None);
            };
            let total = all.len() as u64;
            let start = total.saturating_sub(suffix_bytes) as usize;
            Ok(Some((all[start..].to_vec(), total)))
        }
    }
}

/// Shared [`ZarrStore::get_suffix_with_size_and_validator`] implementation for a resolved
/// [`ChunkTarget`].
pub async fn fetch_target_suffix_with_size_and_validator(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
    suffix_bytes: u64,
) -> Result<Option<SuffixWithSizeAndValidator>, VirtualStoreError> {
    match target {
        ChunkTarget::StoreKey(k) => {
            inner
                .get_suffix_with_size_and_validator(&k, suffix_bytes)
                .await
        }
        other => Ok(
            fetch_target_suffix_with_size(outer, inner, logical_key, other, suffix_bytes)
                .await?
                .map(|(raw, total)| (raw, total, None)),
        ),
    }
}

/// Shared [`ZarrStore::get_shard_index_tail`] implementation for a resolved [`ChunkTarget`].
#[allow(clippy::too_many_arguments)]
pub async fn fetch_target_shard_index_tail(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
    index_bytes: u64,
    demanded_chunks: usize,
    total_inner_chunks: usize,
    uncompressed_shard_bytes: u64,
) -> Result<Option<ShardIndexTail>, VirtualStoreError> {
    match target {
        ChunkTarget::StoreKey(k) => {
            inner
                .get_shard_index_tail(
                    &k,
                    index_bytes,
                    demanded_chunks,
                    total_inner_chunks,
                    uncompressed_shard_bytes,
                )
                .await
        }
        other => {
            let Some((raw, total_size, validator)) = fetch_target_suffix_with_size_and_validator(
                outer,
                inner,
                logical_key,
                other,
                index_bytes,
            )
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
        }
    }
}

/// Shared [`ZarrStore::get_ranges_for_key`] implementation for a resolved [`ChunkTarget`].
pub async fn fetch_target_ranges_for_key(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
    ranges: &[(u64, u64)],
) -> Result<Vec<Option<Vec<u8>>>, VirtualStoreError> {
    match target {
        ChunkTarget::StoreKey(k) => inner.get_ranges_for_key(&k, ranges).await,
        ChunkTarget::Inline(bytes) => {
            let cap = outer.max_chunk_bytes();
            for &(_, len) in ranges {
                check_inline_cap(cap, logical_key, usize::try_from(len).unwrap_or(usize::MAX))?;
            }
            slice_inline_ranges(logical_key, &bytes, ranges)
        }
        ChunkTarget::StoreByteRange {
            key,
            offset,
            length,
        } => {
            if ranges.is_empty() {
                return Ok(Vec::new());
            }
            let translated = translate_slice_ranges(
                outer.max_chunk_bytes(),
                logical_key,
                offset,
                length,
                ranges,
            )?;
            let wanted = nonempty_ranges(&translated);
            let payloads = if wanted.is_empty() {
                Vec::new()
            } else {
                inner
                    .get_ranges_for_key(&key, &wanted)
                    .await
                    .map_err(|err| virtual_target_error(logical_key, &key, Some(err)))?
            };
            let fetched = validate_range_batch_payloads(logical_key, &key, wanted.len(), payloads)?;
            Ok(merge_empty_ranges(&translated, fetched))
        }
        ChunkTarget::ExternalByteRange {
            uri,
            offset,
            length,
        } => {
            outer.check_external_uri(&uri)?;
            if ranges.is_empty() {
                return Ok(Vec::new());
            }
            let translated = translate_slice_ranges(
                outer.max_chunk_bytes(),
                logical_key,
                offset,
                length,
                ranges,
            )?;
            let wanted = nonempty_ranges(&translated);
            let payloads = if wanted.is_empty() {
                Vec::new()
            } else {
                outer
                    .get_external_ranges(&uri, &wanted)
                    .await
                    .map_err(|err| virtual_target_error(logical_key, &uri, Some(err)))?
            };
            let fetched = validate_range_batch_payloads(logical_key, &uri, wanted.len(), payloads)?;
            Ok(merge_empty_ranges(&translated, fetched))
        }
        ChunkTarget::ExternalWholeObject { uri } => {
            outer.check_external_uri(&uri)?;
            if ranges.is_empty() {
                return Ok(Vec::new());
            }
            let cap = outer.max_chunk_bytes();
            for &(off, len) in ranges {
                if len > cap as u64 {
                    return Err(VirtualStoreError::ChunkTooLarge {
                        chunk_key: logical_key.to_string(),
                        bytes: usize::try_from(len).unwrap_or(usize::MAX),
                        cap,
                    });
                }
                checked_range_end(logical_key, off, len)?;
            }
            let Some(all) = fetch_target_get(
                outer,
                inner,
                logical_key,
                ChunkTarget::ExternalWholeObject { uri },
            )
            .await?
            else {
                return Ok(vec![None; ranges.len()]);
            };
            slice_inline_ranges(logical_key, &all, ranges)
        }
    }
}

/// Shared [`ZarrStore::get_ranges_for_key_validated`] implementation for a resolved
/// [`ChunkTarget`].
pub async fn fetch_target_ranges_for_key_validated(
    outer: &dyn ZarrStore,
    inner: &dyn ZarrStore,
    logical_key: &str,
    target: ChunkTarget,
    ranges: &[(u64, u64)],
    validator: Option<&str>,
) -> Result<Vec<Option<Vec<u8>>>, VirtualStoreError> {
    match target {
        ChunkTarget::StoreKey(k) => {
            inner
                .get_ranges_for_key_validated(&k, ranges, validator)
                .await
        }
        ChunkTarget::StoreByteRange {
            key,
            offset,
            length,
        } => {
            if ranges.is_empty() {
                return Ok(Vec::new());
            }
            let translated = translate_slice_ranges(
                outer.max_chunk_bytes(),
                logical_key,
                offset,
                length,
                ranges,
            )?;
            let wanted = nonempty_ranges(&translated);
            let payloads = if wanted.is_empty() {
                Vec::new()
            } else {
                inner
                    .get_ranges_for_key_validated(&key, &wanted, validator)
                    .await
                    .map_err(|err| virtual_target_error(logical_key, &key, Some(err)))?
            };
            let fetched = validate_range_batch_payloads(logical_key, &key, wanted.len(), payloads)?;
            Ok(merge_empty_ranges(&translated, fetched))
        }
        other => fetch_target_ranges_for_key(outer, inner, logical_key, other, ranges).await,
    }
}

/// Adapter attaching a [`VirtualChunkResolver`] to any underlying [`ZarrStore`].
pub struct VirtualZarrStore<S, R> {
    /// Backing store that serves unresolved keys, store keys, and external reads.
    pub inner: S,
    /// Resolver translating logical keys into [`ChunkLocation`]s.
    pub resolver: R,
    /// Treat this store as remote-origin (refusing local targets) even if `inner` is not.
    pub remote: bool,
}

impl<S, R> std::fmt::Debug for VirtualZarrStore<S, R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VirtualZarrStore")
            .field("remote", &self.remote)
            .finish_non_exhaustive()
    }
}

impl<S, R> VirtualZarrStore<S, R> {
    /// Wrap `inner` with `resolver`; `remote` forces remote-origin endpoint policy.
    pub fn new(inner: S, resolver: R, remote: bool) -> Self {
        Self {
            inner,
            resolver,
            remote,
        }
    }
}

/// Implement the 10 resolved-read [`ZarrStore`] methods by delegating to a private
/// `self.prepare_read(key)` hook returning `(&dyn ZarrStore, &str, impl Future<Output = Result<Option<ChunkTarget>, VirtualStoreError>>)`.
#[doc(hidden)]
#[macro_export]
macro_rules! impl_resolved_reads {
    () => {
        fn get<'a>(
            &'a self,
            key: &'a str,
        ) -> $crate::BoxFuture<'a, Result<Option<Vec<u8>>, $crate::VirtualStoreError>> {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    return Ok(None);
                };
                $crate::virtual_store::fetch_target_get(self, backing, logical_key, target).await
            })
        }

        fn get_range<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
        ) -> $crate::BoxFuture<'a, Result<Option<Vec<u8>>, $crate::VirtualStoreError>> {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    return Ok(None);
                };
                $crate::virtual_store::fetch_target_range(
                    self,
                    backing,
                    logical_key,
                    target,
                    start,
                    end,
                )
                .await
            })
        }

        fn get_range_with_validator<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
        ) -> $crate::BoxFuture<
            'a,
            Result<Option<$crate::RangeWithValidator>, $crate::VirtualStoreError>,
        > {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    return Ok(None);
                };
                $crate::virtual_store::fetch_target_range_with_validator(
                    self,
                    backing,
                    logical_key,
                    target,
                    start,
                    end,
                )
                .await
            })
        }

        fn get_range_validated<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
            validator: Option<&'a str>,
        ) -> $crate::BoxFuture<'a, Result<Option<Vec<u8>>, $crate::VirtualStoreError>> {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    return Ok(None);
                };
                $crate::virtual_store::fetch_target_range_validated(
                    self,
                    backing,
                    logical_key,
                    target,
                    start,
                    end,
                    validator,
                )
                .await
            })
        }

        fn size<'a>(
            &'a self,
            key: &'a str,
        ) -> $crate::BoxFuture<'a, Result<Option<u64>, $crate::VirtualStoreError>> {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    return Ok(None);
                };
                $crate::virtual_store::fetch_target_size(self, backing, logical_key, target).await
            })
        }

        fn get_suffix_with_size<'a>(
            &'a self,
            key: &'a str,
            suffix_bytes: u64,
        ) -> $crate::BoxFuture<
            'a,
            Result<Option<$crate::SuffixWithSize>, $crate::VirtualStoreError>,
        > {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    return Ok(None);
                };
                $crate::virtual_store::fetch_target_suffix_with_size(
                    self,
                    backing,
                    logical_key,
                    target,
                    suffix_bytes,
                )
                .await
            })
        }

        fn get_suffix_with_size_and_validator<'a>(
            &'a self,
            key: &'a str,
            suffix_bytes: u64,
        ) -> $crate::BoxFuture<
            'a,
            Result<Option<$crate::SuffixWithSizeAndValidator>, $crate::VirtualStoreError>,
        > {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    return Ok(None);
                };
                $crate::virtual_store::fetch_target_suffix_with_size_and_validator(
                    self,
                    backing,
                    logical_key,
                    target,
                    suffix_bytes,
                )
                .await
            })
        }

        fn get_shard_index_tail<'a>(
            &'a self,
            key: &'a str,
            index_bytes: u64,
            demanded_chunks: usize,
            total_inner_chunks: usize,
            uncompressed_shard_bytes: u64,
        ) -> $crate::BoxFuture<
            'a,
            Result<Option<$crate::ShardIndexTail>, $crate::VirtualStoreError>,
        > {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    return Ok(None);
                };
                $crate::virtual_store::fetch_target_shard_index_tail(
                    self,
                    backing,
                    logical_key,
                    target,
                    index_bytes,
                    demanded_chunks,
                    total_inner_chunks,
                    uncompressed_shard_bytes,
                )
                .await
            })
        }

        fn get_ranges_for_key<'a>(
            &'a self,
            key: &'a str,
            ranges: &'a [(u64, u64)],
        ) -> $crate::BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, $crate::VirtualStoreError>> {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    $crate::virtual_store::check_ranges_overflow(logical_key, ranges)?;
                    return Ok(vec![None; ranges.len()]);
                };
                $crate::virtual_store::fetch_target_ranges_for_key(
                    self,
                    backing,
                    logical_key,
                    target,
                    ranges,
                )
                .await
            })
        }

        fn get_ranges_for_key_validated<'a>(
            &'a self,
            key: &'a str,
            ranges: &'a [(u64, u64)],
            validator: Option<&'a str>,
        ) -> $crate::BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, $crate::VirtualStoreError>> {
            let (backing, logical_key, target_fut) = self.prepare_read(key);
            Box::pin(async move {
                let Some(target) = target_fut.await? else {
                    $crate::virtual_store::check_ranges_overflow(logical_key, ranges)?;
                    return Ok(vec![None; ranges.len()]);
                };
                $crate::virtual_store::fetch_target_ranges_for_key_validated(
                    self,
                    backing,
                    logical_key,
                    target,
                    ranges,
                    validator,
                )
                .await
            })
        }
    };
}

/// Resolution as seen through the wrapper: keys the inner resolver does not know fall back to the
/// same key in `inner`, exactly as single-key reads do, so batch reads
/// ([`fetch_chunk_payloads`]) and single-key reads agree on `Ok(None)`.
impl<S: ZarrStore, R: VirtualChunkResolver> VirtualChunkResolver for VirtualZarrStore<S, R> {
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<ChunkLocation>, VirtualStoreError>> {
        Box::pin(async move {
            Ok(Some(match self.resolver.resolve_chunk(key).await? {
                Some(loc) => loc,
                None => ChunkLocation::StoreKey(key.to_string()),
            }))
        })
    }

    fn resolve_chunks<'a>(
        &'a self,
        keys: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Option<ChunkLocation>>, VirtualStoreError>> {
        Box::pin(async move {
            let resolved = self.resolver.resolve_chunks(keys).await?;
            Ok(resolved
                .into_iter()
                .zip(keys)
                .map(|(loc, key)| Some(loc.unwrap_or_else(|| ChunkLocation::StoreKey(key.clone()))))
                .collect())
        })
    }
}

impl<S: ZarrStore, R: VirtualChunkResolver> VirtualZarrStore<S, R> {
    fn prepare_read<'a>(
        &'a self,
        key: &'a str,
    ) -> (
        &'a dyn ZarrStore,
        &'a str,
        impl std::future::Future<Output = Result<Option<ChunkTarget>, VirtualStoreError>> + 'a,
    ) {
        (&self.inner, key, async move {
            match self.resolver.resolve_chunk(key).await? {
                Some(loc) => Ok(Some(ChunkTarget::from(loc))),
                None => Ok(Some(ChunkTarget::StoreKey(key.to_string()))),
            }
        })
    }
}

/// Delegate orthogonal [`ZarrStore`] pass-through capability groups (`resolved_key`, `listing`, `external_io`) to an inner store field.
#[doc(hidden)]
#[macro_export]
macro_rules! impl_store_forwarding {
    ($field:ident; $($group:ident),+ $(,)?) => {
        $($crate::impl_store_forwarding!(@group $field; $group);)+
    };
    (@group $field:ident; resolved_key) => {
        fn get_resolved_store_key<'a>(
            &'a self,
            key: &'a str,
        ) -> $crate::BoxFuture<'a, Result<Option<Vec<u8>>, $crate::VirtualStoreError>> {
            self.$field.get(key)
        }
    };
    (@group $field:ident; listing) => {
        fn list_dir<'a>(
            &'a self,
            prefix: &'a str,
        ) -> $crate::BoxFuture<'a, Result<Option<Vec<String>>, $crate::VirtualStoreError>> {
            self.$field.list_dir(prefix)
        }
        fn list_prefix_objects<'a>(
            &'a self,
            prefix: &'a str,
            max_keys: usize,
        ) -> $crate::BoxFuture<'a, Result<Option<Vec<String>>, $crate::VirtualStoreError>> {
            self.$field.list_prefix_objects(prefix, max_keys)
        }
    };
    (@group $field:ident; external_io) => {
        fn is_remote_store(&self) -> bool { self.$field.is_remote_store() }
        fn check_external_uri(&self, uri: &str) -> Result<(), $crate::VirtualStoreError> {
            self.$field.check_external_uri(uri)
        }
        fn get_external_ranges<'a>(
            &'a self,
            uri: &'a str,
            ranges: &'a [(u64, u64)],
        ) -> $crate::BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, $crate::VirtualStoreError>> {
            self.$field.get_external_ranges(uri, ranges)
        }
        fn get_external_object<'a>(
            &'a self,
            uri: &'a str,
            max_bytes: usize,
        ) -> $crate::BoxFuture<'a, Result<Option<Vec<u8>>, $crate::VirtualStoreError>> {
            self.$field.get_external_object(uri, max_bytes)
        }
    };
}

impl<S: ZarrStore, R: VirtualChunkResolver> ZarrStore for VirtualZarrStore<S, R> {
    crate::impl_store_forwarding!(inner; resolved_key, listing);
    crate::impl_resolved_reads!();

    fn virtual_resolver(&self) -> Option<&dyn VirtualChunkResolver> {
        Some(self)
    }

    fn is_remote_store(&self) -> bool {
        self.remote || self.inner.is_remote_store()
    }

    fn max_chunk_bytes(&self) -> usize {
        self.inner.max_chunk_bytes()
    }

    fn check_external_uri(&self, uri: &str) -> Result<(), VirtualStoreError> {
        crate::policy::check_origin(self.is_remote_store(), uri)?;
        self.inner.check_external_uri(uri)
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, VirtualStoreError>> {
        Box::pin(async move {
            self.check_external_uri(uri)?;
            check_external_range_batch(self.max_chunk_bytes(), uri, ranges)?;
            self.inner.get_external_ranges(uri, ranges).await
        })
    }

    fn get_external_object<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
        Box::pin(async move {
            self.check_external_uri(uri)?;
            self.inner.get_external_object(uri, max_bytes).await
        })
    }
}

#[cfg(all(test, feature = "kerchunk"))]
mod tests;
