//! The one read pipeline shared by every virtual store, and [`VirtualStore`].
//!
//! [`IcechunkStore`](crate::IcechunkStore), [`KerchunkStore`](crate::KerchunkStore) and
//! [`VirtualStore`] each hand this module a resolver, a backing store, an endpoint policy and
//! read limits. Single-key reads, range lists and batches all go through the same functions, so
//! the per-read cap, the empty-range rule and the hole rule cannot drift between paths:
//!
//! - **Holes.** A key the resolver does not know is `Ok(None)`. So is a whole-object
//!   [`ChunkLocation::Store`] whose object is missing. A ranged store slice or an external target
//!   that is missing is an error: the manifest vouched for it.
//! - **Cap.** [`ReadLimits::max_chunk_bytes`] (lowered by [`GetOptions::max_bytes`]) applies to
//!   the bytes each request materialises, never at resolution.
//! - **Empty ranges.** An unconditional zero-length range inside a location of known extent
//!   returns empty bytes without a backend call; when a conditional validator (`if_match` or
//!   `if_unmodified_since`) is set, the backend is still consulted.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::future::Future;
use std::sync::Arc;

use bytes::Bytes;
use futures_util::stream::{self, StreamExt, TryStreamExt};

use crate::error::{Error, ErrorKind};
use crate::limits::ReadLimits;
use crate::policy::{AuthorizedUri, EndpointPolicy};
use crate::store::{
    ByteRange, ChunkLocation, ChunkResolver, GetOptions, GetRange, GetResult, MaybeSend, Origin,
    Store, check_len,
};

/// Manifest-pinned conditional validator for an external virtual chunk (e.g. Icechunk
/// `checksum_etag` / `checksum_last_modified`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(not(feature = "icechunk"), allow(dead_code))]
pub(crate) enum ChunkValidator {
    /// Expected ETag (`GetOptions::if_match`).
    Etag(Arc<str>),
    /// Expected last-modified upper bound in seconds since Unix epoch
    /// (`GetOptions::if_unmodified_since`).
    LastModified(u64),
}

/// A resolved chunk location paired with an optional manifest-level source validator.
pub(crate) struct ResolvedChunk {
    pub(crate) loc: ChunkLocation,
    pub(crate) validator: Option<ChunkValidator>,
}

fn has_validator(opts: &GetOptions<'_>) -> bool {
    opts.if_match.is_some() || opts.if_unmodified_since.is_some()
}

fn apply_validator<'a>(
    key: &str,
    opts: GetOptions<'a>,
    validator: Option<&'a ChunkValidator>,
) -> Result<GetOptions<'a>, Error> {
    match validator {
        None => Ok(opts),
        Some(ChunkValidator::Etag(etag)) => {
            if let Some(caller) = opts.if_match
                && caller != etag.as_ref()
            {
                return Err(Error::new(
                    ErrorKind::SourceChanged,
                    "request if_match validator conflicts with manifest checksum_etag",
                )
                .with_key(key));
            }
            Ok(GetOptions {
                if_match: Some(etag.as_ref()),
                ..opts
            })
        }
        Some(ChunkValidator::LastModified(ts)) => {
            let bound = opts
                .if_unmodified_since
                .map_or(*ts, |caller| caller.min(*ts));
            Ok(GetOptions {
                if_unmodified_since: Some(bound),
                ..opts
            })
        }
    }
}

/// Everything the pipeline needs besides the resolver.
pub(crate) struct ReadCtx<'a, S: Store + ?Sized> {
    pub(crate) backing: &'a S,
    pub(crate) origin: Origin,
    pub(crate) policy: &'a EndpointPolicy,
    pub(crate) limits: &'a ReadLimits,
}

impl<S: Store + ?Sized> Clone for ReadCtx<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: Store + ?Sized> Copy for ReadCtx<'_, S> {}

impl<S: Store + ?Sized> ReadCtx<'_, S> {
    fn cap(&self, opts: &GetOptions<'_>) -> u64 {
        let cap = u64::try_from(self.limits.max_chunk_bytes()).unwrap_or(u64::MAX);
        opts.max_bytes.map_or(cap, |m| m.min(cap))
    }

    fn authorize_arc(&self, uri: Arc<str>) -> Result<AuthorizedUri, Error> {
        self.policy.authorize_arc(self.origin, uri)
    }
}

fn check_cap(key: &str, len: u64, cap: u64) -> Result<(), Error> {
    if len > cap {
        return Err(Error::limit("read size in bytes", len, cap).with_key(key));
    }
    Ok(())
}

/// The span `range` selects inside an object of known length `total`.
fn sub_range(key: &str, total: u64, range: Option<GetRange>) -> Result<ByteRange, Error> {
    match range {
        None => ByteRange::new(0, total),
        Some(GetRange::Bounded(r)) if r.end() > total => Err(Error::invalid_input(format!(
            "range {}..{} is out of bounds for a {total}-byte object",
            r.offset(),
            r.end()
        ))
        .with_key(key)),
        Some(GetRange::Bounded(r)) => Ok(r),
        Some(GetRange::Suffix(n)) => {
            let len = n.min(total);
            ByteRange::new(total - len, len)
        }
    }
    .map_err(|e| e.or_key(key))
}

/// Translate `sub` (relative to `slice`) into an absolute range.
fn absolute(slice: ByteRange, sub: ByteRange) -> ByteRange {
    // `sub.end() <= slice.len()` and `slice.end()` fits in `u64`, so this cannot overflow.
    ByteRange::new(slice.offset() + sub.offset(), sub.len()).unwrap_or(slice)
}

fn missing_target(key: &str, target: &str) -> Error {
    Error::new(
        ErrorKind::Backend,
        format!("chunk target {target:?} does not exist"),
    )
    .with_key(key)
}

/// Context for an error raised while reading a resolved target: a target the backend reports as
/// not found is a broken reference, not a missing object.
fn target_error(key: &str, target: &str, err: Error) -> Error {
    if err.kind() == ErrorKind::NotFound {
        missing_target(key, target)
    } else {
        err.or_key(key)
    }
}

/// Validate a whole-object response against the request and the cap.
fn finish_whole(
    key: &str,
    res: GetResult,
    range: Option<GetRange>,
    cap: u64,
) -> Result<GetResult, Error> {
    check_cap(key, res.bytes.len() as u64, cap)?;
    match range {
        Some(GetRange::Bounded(r)) => {
            let bytes = check_len(key, res.bytes, r.len())?;
            Ok(GetResult { bytes, ..res })
        }
        Some(GetRange::Suffix(n)) => {
            let got = res.bytes.len() as u64;
            // With a known object size the tail length is exact; otherwise only bound it.
            let bad = match res.total_size {
                Some(total) => got != n.min(total),
                None => got > n,
            };
            if bad {
                return Err(Error::new(
                    ErrorKind::Backend,
                    format!("store returned {got} bytes for a {n}-byte suffix"),
                )
                .with_key(key));
            }
            Ok(res)
        }
        _ => Ok(res),
    }
}

/// Validate a batch of range payloads: one per wanted range, each exactly its length.
fn check_batch(target: &str, got: Vec<Bytes>, wanted: &[ByteRange]) -> Result<Vec<Bytes>, Error> {
    if got.len() != wanted.len() {
        return Err(Error::new(
            ErrorKind::Backend,
            format!(
                "range read returned {} payloads for {} ranges",
                got.len(),
                wanted.len()
            ),
        )
        .with_key(target));
    }
    got.into_iter()
        .zip(wanted)
        .map(|(b, r)| check_len(target, b, r.len()))
        .collect()
}

/// Which backend object a ranged read goes to.
enum Target<'t> {
    Store(&'t str),
    External(&'t AuthorizedUri),
}

impl Target<'_> {
    fn name(&self) -> &str {
        match self {
            Self::Store(k) => k,
            Self::External(u) => u.as_str(),
        }
    }

    async fn get<S: Store + ?Sized>(
        &self,
        ctx: &ReadCtx<'_, S>,
        opts: GetOptions<'_>,
    ) -> Result<Option<GetResult>, Error> {
        match self {
            Self::Store(k) => ctx.backing.get(k, opts).await,
            Self::External(u) => ctx.backing.get_external(u, opts).await,
        }
    }

    async fn get_ranges<S: Store + ?Sized>(
        &self,
        ctx: &ReadCtx<'_, S>,
        ranges: &[ByteRange],
        opts: GetOptions<'_>,
    ) -> Result<Option<Vec<Bytes>>, Error> {
        match self {
            Self::Store(k) => ctx.backing.get_ranges(k, ranges, opts).await,
            // `get_external_ranges` carries no validators, so honour `if_match` /
            // `if_unmodified_since` range by range.
            Self::External(u) if has_validator(&opts) => {
                // Index rather than iterate `ranges` so the future stays `Send` (rust-lang/rust#102211).
                let results: Vec<Option<GetResult>> = stream::iter(0..ranges.len())
                    .map(|i| {
                        ctx.backing
                            .get_external(u, opts.with_range(GetRange::Bounded(ranges[i])))
                    })
                    .buffered(4)
                    .try_collect()
                    .await?;
                Ok(results.into_iter().map(|r| r.map(|r| r.bytes)).collect())
            }
            Self::External(u) => ctx.backing.get_external_ranges(u, ranges).await,
        }
    }
}

/// Read a whole backing-store object (missing object = hole).
async fn read_store_whole<S: Store + ?Sized>(
    ctx: &ReadCtx<'_, S>,
    key: &str,
    skey: &str,
    opts: GetOptions<'_>,
    cap: u64,
) -> Result<Option<GetResult>, Error> {
    if let Some(GetRange::Bounded(r)) = opts.range {
        check_cap(key, r.len(), cap)?;
    }
    let Some(res) = ctx
        .backing
        .get(skey, opts.with_max_bytes(cap))
        .await
        .map_err(|e| e.or_key(skey))?
    else {
        return Ok(None);
    };
    finish_whole(key, res, opts.range, cap).map(Some)
}

/// Read a slice of known extent from a store key or an external target.
async fn read_slice<S: Store + ?Sized>(
    ctx: &ReadCtx<'_, S>,
    key: &str,
    target: Target<'_>,
    slice: ByteRange,
    opts: GetOptions<'_>,
    cap: u64,
) -> Result<Option<GetResult>, Error> {
    let sub = sub_range(key, slice.len(), opts.range)?;
    check_cap(key, sub.len(), cap)?;
    if sub.is_empty() && !has_validator(&opts) {
        return Ok(Some(
            GetResult::new(Bytes::new()).with_total_size(slice.len()),
        ));
    }
    let req_range = if sub.is_empty() {
        GetRange::Suffix(0)
    } else {
        GetRange::Bounded(absolute(slice, sub))
    };
    let req = GetOptions {
        range: Some(req_range),
        if_match: opts.if_match,
        if_unmodified_since: opts.if_unmodified_since,
        max_bytes: Some(cap),
    };
    let name = target.name();
    let res = target
        .get(ctx, req)
        .await
        .map_err(|e| target_error(key, name, e))?
        .ok_or_else(|| missing_target(key, name))?;
    let bytes = check_len(name, res.bytes, sub.len()).map_err(|e| e.with_key(key))?;
    Ok(Some(GetResult {
        bytes,
        total_size: Some(slice.len()),
        validator: res.validator,
    }))
}

/// Read `loc` (the resolution of logical `key`) honouring `opts`.
pub(crate) async fn read_location<S: Store + ?Sized>(
    ctx: &ReadCtx<'_, S>,
    key: &str,
    loc: ChunkLocation,
    opts: GetOptions<'_>,
) -> Result<Option<GetResult>, Error> {
    let cap = ctx.cap(&opts);
    match loc {
        ChunkLocation::Inline(bytes) => {
            let total = bytes.len() as u64;
            let sub = sub_range(key, total, opts.range)?;
            check_cap(key, sub.len(), cap)?;
            // `sub` lies within `bytes`, whose length is a `usize`.
            let slice = bytes.slice(sub.offset() as usize..sub.end() as usize);
            Ok(Some(GetResult::new(slice).with_total_size(total)))
        }
        ChunkLocation::Store {
            key: skey,
            range: None,
        } => read_store_whole(ctx, key, &skey, opts, cap).await,
        ChunkLocation::Store {
            key: skey,
            range: Some(slice),
        } => read_slice(ctx, key, Target::Store(&skey), slice, opts, cap).await,
        ChunkLocation::External { uri, range } => {
            let auth = ctx.authorize_arc(uri)?;
            match range {
                Some(slice) => {
                    read_slice(ctx, key, Target::External(&auth), slice, opts, cap).await
                }
                None => {
                    if let Some(GetRange::Bounded(r)) = opts.range {
                        check_cap(key, r.len(), cap)?;
                    }
                    let res = ctx
                        .backing
                        .get_external(&auth, opts.with_max_bytes(cap))
                        .await
                        .map_err(|e| target_error(key, auth.as_str(), e))?
                        .ok_or_else(|| missing_target(key, auth.as_str()))?;
                    finish_whole(key, res, opts.range, cap).map(Some)
                }
            }
        }
    }
}

/// Read `ranges` of a slice of known extent, skipping the backend for empty ranges.
async fn read_slice_ranges<S: Store + ?Sized>(
    ctx: &ReadCtx<'_, S>,
    key: &str,
    target: Target<'_>,
    slice: ByteRange,
    ranges: &[ByteRange],
    opts: GetOptions<'_>,
) -> Result<Vec<Bytes>, Error> {
    let mut absolute_ranges = Vec::with_capacity(ranges.len());
    let mut has_empty = false;
    for &r in ranges {
        let sub = sub_range(key, slice.len(), Some(GetRange::Bounded(r)))?;
        let abs = absolute(slice, sub);
        has_empty |= abs.is_empty();
        absolute_ranges.push(abs);
    }
    let name = target.name();
    if !has_empty {
        if absolute_ranges.is_empty() {
            return Ok(Vec::new());
        }
        let got = target
            .get_ranges(ctx, &absolute_ranges, opts)
            .await
            .map_err(|e| target_error(key, name, e))?
            .ok_or_else(|| missing_target(key, name))?;
        return check_batch(name, got, &absolute_ranges).map_err(|e| e.with_key(key));
    }
    let wanted: Vec<ByteRange> = absolute_ranges
        .iter()
        .copied()
        .filter(|r| !r.is_empty())
        .collect();
    let mut fetched = if wanted.is_empty() {
        if has_validator(&opts) && !absolute_ranges.is_empty() {
            let req = GetOptions {
                range: Some(GetRange::Suffix(0)),
                ..opts
            };
            let res = target
                .get(ctx, req)
                .await
                .map_err(|e| target_error(key, name, e))?
                .ok_or_else(|| missing_target(key, name))?;
            check_len(name, res.bytes, 0).map_err(|e| e.with_key(key))?;
        }
        Vec::new()
    } else {
        let got = target
            .get_ranges(ctx, &wanted, opts)
            .await
            .map_err(|e| target_error(key, name, e))?
            .ok_or_else(|| missing_target(key, name))?;
        check_batch(name, got, &wanted).map_err(|e| e.with_key(key))?
    }
    .into_iter();
    Ok(absolute_ranges
        .iter()
        .map(|r| {
            if r.is_empty() {
                Bytes::new()
            } else {
                fetched.next().unwrap_or_default()
            }
        })
        .collect())
}

/// Read several `ranges` of a whole backing-store object (missing object = hole).
async fn read_store_whole_ranges<S: Store + ?Sized>(
    ctx: &ReadCtx<'_, S>,
    key: &str,
    skey: &str,
    ranges: &[ByteRange],
    opts: GetOptions<'_>,
) -> Result<Option<Vec<Bytes>>, Error> {
    let cap = ctx.cap(&opts);
    for r in ranges {
        check_cap(key, r.len(), cap)?;
    }
    let opts = GetOptions {
        range: None,
        if_match: opts.if_match,
        if_unmodified_since: opts.if_unmodified_since,
        max_bytes: Some(cap),
    };
    match ctx
        .backing
        .get_ranges(skey, ranges, opts)
        .await
        .map_err(|e| e.or_key(skey))?
    {
        None => Ok(None),
        Some(got) => check_batch(skey, got, ranges).map(Some),
    }
}

/// Read several `ranges` of `loc` (the resolution of logical `key`), in caller order.
pub(crate) async fn read_location_ranges<S: Store + ?Sized>(
    ctx: &ReadCtx<'_, S>,
    key: &str,
    loc: ChunkLocation,
    ranges: &[ByteRange],
    opts: GetOptions<'_>,
) -> Result<Option<Vec<Bytes>>, Error> {
    // Same refusal order as `read_location`: authorization, then bounds of a known extent,
    // then the byte cap. Authorize external targets once and reuse the capability below.
    let (auth, extent) = match &loc {
        ChunkLocation::Inline(bytes) => (None, Some(bytes.len() as u64)),
        ChunkLocation::Store {
            range: Some(slice), ..
        } => (None, Some(slice.len())),
        ChunkLocation::External { uri, range } => {
            let auth = ctx.authorize_arc(Arc::clone(uri))?;
            (Some(auth), range.map(|slice| slice.len()))
        }
        _ => (None, None),
    };
    if ranges.is_empty() {
        return Ok(Some(Vec::new()));
    }
    if let Some(total) = extent {
        for &r in ranges {
            sub_range(key, total, Some(GetRange::Bounded(r)))?;
        }
    }
    let cap = ctx.cap(&opts);
    for r in ranges {
        check_cap(key, r.len(), cap)?;
    }
    let opts = GetOptions {
        range: None,
        if_match: opts.if_match,
        if_unmodified_since: opts.if_unmodified_since,
        max_bytes: Some(cap),
    };
    match loc {
        ChunkLocation::Inline(bytes) => {
            let total = bytes.len() as u64;
            let mut out = Vec::with_capacity(ranges.len());
            for &r in ranges {
                let sub = sub_range(key, total, Some(GetRange::Bounded(r)))?;
                out.push(bytes.slice(sub.offset() as usize..sub.end() as usize));
            }
            Ok(Some(out))
        }
        ChunkLocation::Store {
            key: skey,
            range: None,
        } => match ctx
            .backing
            .get_ranges(&skey, ranges, opts)
            .await
            .map_err(|e| e.or_key(&skey))?
        {
            None => Ok(None),
            Some(got) => check_batch(&skey, got, ranges).map(Some),
        },
        ChunkLocation::Store {
            key: skey,
            range: Some(slice),
        } => read_slice_ranges(ctx, key, Target::Store(&skey), slice, ranges, opts)
            .await
            .map(Some),
        ChunkLocation::External { uri, range } => {
            let auth = match auth {
                Some(a) => a,
                None => ctx.authorize_arc(uri)?,
            };
            match range {
                Some(slice) => {
                    read_slice_ranges(ctx, key, Target::External(&auth), slice, ranges, opts)
                        .await
                        .map(Some)
                }
                None => {
                    let got = Target::External(&auth)
                        .get_ranges(ctx, ranges, opts)
                        .await
                        .map_err(|e| target_error(key, auth.as_str(), e))?
                        .ok_or_else(|| missing_target(key, auth.as_str()))?;
                    check_batch(auth.as_str(), got, ranges)
                        .map(Some)
                        .map_err(|e| e.with_key(key))
                }
            }
        }
    }
}

type Group = Vec<(usize, ByteRange)>;

enum SingleWork {
    StoreWhole(Arc<str>),
    ExternalWhole(AuthorizedUri, Option<ChunkValidator>),
    ExternalSliceValidated(AuthorizedUri, ByteRange, ChunkValidator),
}

enum BatchWork {
    Single(usize, SingleWork),
    StoreGroup(Arc<str>, Group),
    ExternalGroup(Arc<str>, AuthorizedUri, Group),
}

enum BatchOutput {
    Single(usize, Option<Bytes>),
    Group(Group, Vec<Bytes>),
}

async fn read_batch_work<S: Store + ?Sized>(
    ctx: &ReadCtx<'_, S>,
    keys: &[&str],
    work: BatchWork,
    opts: GetOptions<'_>,
    cap: u64,
) -> Result<BatchOutput, Error> {
    match work {
        BatchWork::Single(slot, single) => {
            let bytes = read_single_work(ctx, keys[slot], single, opts, cap).await?;
            Ok(BatchOutput::Single(slot, bytes))
        }
        BatchWork::StoreGroup(skey, items) => {
            let first = keys[items[0].0];
            let wanted: Vec<ByteRange> = items.iter().map(|&(_, r)| r).collect();
            let got = ctx
                .backing
                .get_ranges(&skey, &wanted, opts)
                .await
                .map_err(|e| target_error(first, &skey, e))?
                .ok_or_else(|| missing_target(first, &skey))?;
            let got = check_batch(&skey, got, &wanted).map_err(|e| e.with_key(first))?;
            Ok(BatchOutput::Group(items, got))
        }
        BatchWork::ExternalGroup(uri, auth, items) => {
            let first = keys[items[0].0];
            let wanted: Vec<ByteRange> = items.iter().map(|&(_, r)| r).collect();
            let got = ctx
                .backing
                .get_external_ranges(&auth, &wanted)
                .await
                .map_err(|e| target_error(first, &uri, e))?
                .ok_or_else(|| missing_target(first, &uri))?;
            let got = check_batch(&uri, got, &wanted).map_err(|e| e.with_key(first))?;
            Ok(BatchOutput::Group(items, got))
        }
    }
}

async fn read_single_work<S: Store + ?Sized>(
    ctx: &ReadCtx<'_, S>,
    key: &str,
    work: SingleWork,
    opts: GetOptions<'_>,
    cap: u64,
) -> Result<Option<Bytes>, Error> {
    match work {
        SingleWork::StoreWhole(skey) => {
            let Some(res) = ctx
                .backing
                .get(&skey, opts)
                .await
                .map_err(|e| e.or_key(&skey))?
            else {
                return Ok(None);
            };
            finish_whole(key, res, None, cap).map(|r| Some(r.bytes))
        }
        SingleWork::ExternalWhole(auth, validator) => {
            let req = apply_validator(key, opts, validator.as_ref())?;
            let res = ctx
                .backing
                .get_external(&auth, req)
                .await
                .map_err(|e| target_error(key, auth.as_str(), e))?
                .ok_or_else(|| missing_target(key, auth.as_str()))?;
            finish_whole(key, res, None, cap).map(|r| Some(r.bytes))
        }
        SingleWork::ExternalSliceValidated(auth, slice, validator) => {
            let req = apply_validator(key, opts, Some(&validator))?;
            read_slice(ctx, key, Target::External(&auth), slice, req, cap)
                .await
                .map(|opt| opt.map(|r| r.bytes))
        }
    }
}

/// Read whole chunks for `keys` in caller order: one batched resolution, store slices coalesced
/// per backing key, external slices coalesced per authorized target (unless carrying a manifest
/// validator), and whole-object reads run concurrently with range groups. Every authorization and
/// cap check happens before the first backend read.
pub(crate) async fn read_many_resolved<S: Store + ?Sized>(
    ctx: &ReadCtx<'_, S>,
    locs: Vec<Option<ResolvedChunk>>,
    keys: &[&str],
    concurrency: usize,
) -> Result<Vec<Option<Bytes>>, Error> {
    if keys.is_empty() {
        return Ok(Vec::new());
    }
    if locs.len() != keys.len() {
        return Err(Error::new(
            ErrorKind::Backend,
            format!(
                "resolver returned {} locations for {} keys",
                locs.len(),
                keys.len()
            ),
        ));
    }
    let cap = ctx.cap(&GetOptions::default());
    let mut out: Vec<Option<Bytes>> = vec![None; keys.len()];
    let mut singles: Vec<(usize, SingleWork)> = Vec::new();
    let mut store_groups: BTreeMap<Arc<str>, Group> = BTreeMap::new();
    let mut external_groups: BTreeMap<Arc<str>, (AuthorizedUri, Group)> = BTreeMap::new();

    for (slot, resolved) in locs.into_iter().enumerate() {
        let key = keys[slot];
        let Some(ResolvedChunk { loc, validator }) = resolved else {
            continue;
        };
        match loc {
            ChunkLocation::Inline(bytes) => {
                check_cap(key, bytes.len() as u64, cap)?;
                out[slot] = Some(bytes);
            }
            ChunkLocation::Store {
                key: skey,
                range: Some(r),
            } => {
                check_cap(key, r.len(), cap)?;
                if r.is_empty() {
                    out[slot] = Some(Bytes::new());
                } else {
                    store_groups.entry(skey).or_default().push((slot, r));
                }
            }
            ChunkLocation::Store {
                key: skey,
                range: None,
            } => {
                singles.push((slot, SingleWork::StoreWhole(skey)));
            }
            ChunkLocation::External {
                uri,
                range: Some(r),
            } => {
                if let Some(val) = validator {
                    let auth = ctx.authorize_arc(uri)?;
                    check_cap(key, r.len(), cap)?;
                    singles.push((slot, SingleWork::ExternalSliceValidated(auth, r, val)));
                } else {
                    match external_groups.entry(uri) {
                        Entry::Occupied(mut e) => {
                            check_cap(key, r.len(), cap)?;
                            if r.is_empty() {
                                out[slot] = Some(Bytes::new());
                            } else {
                                e.get_mut().1.push((slot, r));
                            }
                        }
                        Entry::Vacant(e) => {
                            let auth = ctx.authorize_arc(Arc::clone(e.key()))?;
                            check_cap(key, r.len(), cap)?;
                            if r.is_empty() {
                                out[slot] = Some(Bytes::new());
                            } else {
                                e.insert((auth, vec![(slot, r)]));
                            }
                        }
                    }
                }
            }
            ChunkLocation::External { uri, range: None } => {
                let auth = ctx.authorize_arc(uri)?;
                singles.push((slot, SingleWork::ExternalWhole(auth, validator)));
            }
        }
    }

    let opts = GetOptions::default().with_max_bytes(cap);
    let conc = concurrency.max(1);

    let mut work = Vec::with_capacity(singles.len() + store_groups.len() + external_groups.len());
    work.extend(
        singles
            .into_iter()
            .map(|(slot, single)| BatchWork::Single(slot, single)),
    );
    work.extend(
        store_groups
            .into_iter()
            .map(|(skey, items)| BatchWork::StoreGroup(skey, items)),
    );
    work.extend(
        external_groups
            .into_iter()
            .map(|(uri, (auth, items))| BatchWork::ExternalGroup(uri, auth, items)),
    );

    let results = if work.is_empty() {
        Vec::new()
    } else if work.len() == 1 {
        let Some(item) = work.pop() else {
            return Ok(out);
        };
        vec![read_batch_work(ctx, keys, item, opts, cap).await?]
    } else {
        stream::iter(work)
            .map(|item| read_batch_work(ctx, keys, item, opts, cap))
            .buffer_unordered(conc)
            .try_collect()
            .await?
    };

    for result in results {
        match result {
            BatchOutput::Single(slot, bytes) => {
                out[slot] = bytes;
            }
            BatchOutput::Group(items, got) => {
                for ((slot, _), bytes) in items.into_iter().zip(got) {
                    out[slot] = Some(bytes);
                }
            }
        }
    }

    Ok(out)
}

/// The pieces a virtual store hands the pipeline. Implemented by every virtual store so their
/// [`Store`] impls are thin calls into the functions below.
pub(crate) trait VirtualParts: ChunkResolver {
    type Backing: Store + ?Sized;
    fn ctx(&self) -> ReadCtx<'_, Self::Backing>;

    #[cfg(any(feature = "kerchunk", feature = "icechunk"))]
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> impl Future<Output = Result<Option<ResolvedChunk>, Error>> + MaybeSend {
        async move {
            Ok(self.resolve(key).await?.map(|loc| ResolvedChunk {
                loc,
                validator: None,
            }))
        }
    }

    fn resolve_chunks<'a>(
        &'a self,
        keys: &'a [&'a str],
        _concurrency: usize,
    ) -> impl Future<Output = Result<Vec<Option<ResolvedChunk>>, Error>> + MaybeSend {
        async move {
            Ok(self
                .resolve_many(keys)
                .await?
                .into_iter()
                .map(|opt| {
                    opt.map(|loc| ResolvedChunk {
                        loc,
                        validator: None,
                    })
                })
                .collect())
        }
    }
}

#[cfg(any(feature = "kerchunk", feature = "icechunk"))]
pub(crate) async fn get_via<T: VirtualParts + ?Sized>(
    this: &T,
    key: &str,
    opts: GetOptions<'_>,
) -> Result<Option<GetResult>, Error> {
    let Some(ResolvedChunk { loc, validator }) = this.resolve_chunk(key).await? else {
        return Ok(None);
    };
    let opts = apply_validator(key, opts, validator.as_ref())?;
    read_location(&this.ctx(), key, loc, opts).await
}

#[cfg(any(feature = "kerchunk", feature = "icechunk"))]
pub(crate) async fn get_ranges_via<T: VirtualParts + ?Sized>(
    this: &T,
    key: &str,
    ranges: &[ByteRange],
    opts: GetOptions<'_>,
) -> Result<Option<Vec<Bytes>>, Error> {
    let Some(ResolvedChunk { loc, validator }) = this.resolve_chunk(key).await? else {
        return Ok(None);
    };
    let opts = apply_validator(key, opts, validator.as_ref())?;
    read_location_ranges(&this.ctx(), key, loc, ranges, opts).await
}

pub(crate) async fn get_many_via<T: VirtualParts + ?Sized>(
    this: &T,
    keys: &[&str],
    concurrency: usize,
) -> Result<Vec<Option<Bytes>>, Error> {
    if keys.is_empty() {
        return Ok(Vec::new());
    }
    let locs = this.resolve_chunks(keys, concurrency).await?;
    read_many_resolved(&this.ctx(), locs, keys, concurrency).await
}

/// A virtual store's own `get_external`: re-authorize under this store's policy (the capability
/// may have been minted by a more permissive one), cap, and forward to the backing store.
pub(crate) async fn get_external_via<T: VirtualParts + ?Sized>(
    this: &T,
    uri: &AuthorizedUri,
    opts: GetOptions<'_>,
) -> Result<Option<GetResult>, Error> {
    let ctx = this.ctx();
    let auth = ctx.authorize_arc(Arc::clone(uri.as_arc()))?;
    let cap = ctx.cap(&opts);
    if let Some(GetRange::Bounded(r)) = opts.range {
        check_cap(uri.as_str(), r.len(), cap)?;
    }
    match ctx
        .backing
        .get_external(&auth, opts.with_max_bytes(cap))
        .await?
    {
        None => Ok(None),
        Some(res) => finish_whole(uri.as_str(), res, opts.range, cap).map(Some),
    }
}

pub(crate) async fn get_external_ranges_via<T: VirtualParts + ?Sized>(
    this: &T,
    uri: &AuthorizedUri,
    ranges: &[ByteRange],
) -> Result<Option<Vec<Bytes>>, Error> {
    let ctx = this.ctx();
    let auth = ctx.authorize_arc(Arc::clone(uri.as_arc()))?;
    let cap = ctx.cap(&GetOptions::default());
    for r in ranges {
        check_cap(uri.as_str(), r.len(), cap)?;
    }
    match ctx.backing.get_external_ranges(&auth, ranges).await? {
        None => Ok(None),
        Some(got) => check_batch(uri.as_str(), got, ranges).map(Some),
    }
}

/// What [`VirtualStore`] does with a key its resolver does not know.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Unresolved {
    /// The key is a hole: reads return `Ok(None)`.
    Missing,
    /// The key is read from the inner store unchanged (useful for metadata documents a
    /// chunk-only manifest does not list).
    PassThrough,
}

/// Adapter attaching your own [`ChunkResolver`] to any backing [`Store`].
///
/// Reads, range lists and batches ([`Store::get_many`]) share one pipeline, so they agree on
/// holes, limits and endpoint authorization.
///
/// ```
/// use std::future::{self, Future};
/// use zarr_virtual::{
///     ChunkLocation, ChunkResolver, EndpointPolicy, Error, GetOptions, MaybeSend, MemoryStore,
///     ReadLimits, Store, Unresolved, VirtualStore,
/// };
///
/// struct Renamer;
/// impl ChunkResolver for Renamer {
///     fn resolve<'a>(
///         &'a self,
///         key: &'a str,
///     ) -> impl Future<Output = Result<Option<ChunkLocation>, Error>> + MaybeSend {
///         let loc = (key == "a/0").then(|| ChunkLocation::Store { key: "blob".into(), range: None });
///         future::ready(Ok(loc))
///     }
/// }
///
/// # futures_executor::block_on(async {
/// let mut inner = MemoryStore::new();
/// inner.insert("blob", b"payload".to_vec());
/// inner.insert("zarr.json", b"{}".to_vec());
/// let store = VirtualStore::new(
///     inner,
///     Renamer,
///     Unresolved::PassThrough,
///     EndpointPolicy::default(),
///     ReadLimits::default(),
/// );
/// let got = store.get("a/0", GetOptions::default()).await?.unwrap();
/// assert_eq!(&got.bytes[..], b"payload");
/// assert!(store.get("zarr.json", GetOptions::default()).await?.is_some());
/// # Ok::<(), zarr_virtual::Error>(())
/// # }).unwrap();
/// ```
pub struct VirtualStore<S, R> {
    inner: S,
    resolver: R,
    unresolved: Unresolved,
    policy: EndpointPolicy,
    limits: ReadLimits,
}

impl<S, R> std::fmt::Debug for VirtualStore<S, R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VirtualStore")
            .field("unresolved", &self.unresolved)
            .field("policy", &self.policy)
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl<S, R> VirtualStore<S, R> {
    /// Wrap `inner` with `resolver`. Unknown keys follow `unresolved`; external targets must
    /// pass `policy` under `inner`'s [`Origin`]; every read obeys `limits`.
    pub fn new(
        inner: S,
        resolver: R,
        unresolved: Unresolved,
        policy: EndpointPolicy,
        limits: ReadLimits,
    ) -> Self {
        Self {
            inner,
            resolver,
            unresolved,
            policy,
            limits,
        }
    }

    /// The backing store.
    #[inline]
    pub fn inner(&self) -> &S {
        &self.inner
    }

    /// The resolver.
    #[inline]
    pub fn resolver(&self) -> &R {
        &self.resolver
    }

    /// What happens to keys the resolver does not know.
    #[inline]
    pub fn unresolved(&self) -> Unresolved {
        self.unresolved
    }

    /// The endpoint policy applied to external targets.
    #[inline]
    pub fn policy(&self) -> &EndpointPolicy {
        &self.policy
    }

    /// The read limits.
    #[inline]
    pub fn limits(&self) -> &ReadLimits {
        &self.limits
    }
}

impl<S, R> VirtualStore<S, R> {
    fn fallback(&self, key: &str, loc: Option<ChunkLocation>) -> Option<ChunkLocation> {
        match (loc, self.unresolved) {
            (Some(loc), _) => Some(loc),
            (None, Unresolved::Missing) => None,
            (None, Unresolved::PassThrough) => Some(ChunkLocation::Store {
                key: Arc::from(key),
                range: None,
            }),
        }
    }
}

/// Resolution as the wrapper sees it: the inner resolver, with [`Unresolved`] applied. Single-key
/// reads and batches both go through this, so they agree on unknown keys.
impl<S: Store, R: ChunkResolver> ChunkResolver for VirtualStore<S, R> {
    async fn resolve(&self, key: &str) -> Result<Option<ChunkLocation>, Error> {
        let loc = self.resolver.resolve(key).await?;
        Ok(self.fallback(key, loc))
    }

    async fn resolve_many(&self, keys: &[&str]) -> Result<Vec<Option<ChunkLocation>>, Error> {
        let locs = self.resolver.resolve_many(keys).await?;
        if locs.len() != keys.len() {
            return Err(Error::new(
                ErrorKind::Backend,
                format!(
                    "resolver returned {} locations for {} keys",
                    locs.len(),
                    keys.len()
                ),
            ));
        }
        Ok(locs
            .into_iter()
            .zip(keys)
            .map(|(loc, key)| self.fallback(key, loc))
            .collect())
    }
}

impl<S: Store, R: ChunkResolver> VirtualParts for VirtualStore<S, R> {
    type Backing = S;
    fn ctx(&self) -> ReadCtx<'_, S> {
        ReadCtx {
            backing: &self.inner,
            origin: self.inner.origin(),
            policy: &self.policy,
            limits: &self.limits,
        }
    }
}

impl<S: Store, R: ChunkResolver> Store for VirtualStore<S, R> {
    async fn get(&self, key: &str, opts: GetOptions<'_>) -> Result<Option<GetResult>, Error> {
        let ctx = self.ctx();
        match self.resolver.resolve(key).await? {
            Some(loc) => read_location(&ctx, key, loc, opts).await,
            None => match self.unresolved {
                Unresolved::Missing => Ok(None),
                Unresolved::PassThrough => {
                    let cap = ctx.cap(&opts);
                    read_store_whole(&ctx, key, key, opts, cap).await
                }
            },
        }
    }

    fn origin(&self) -> Origin {
        self.inner.origin()
    }

    async fn get_ranges(
        &self,
        key: &str,
        ranges: &[ByteRange],
        opts: GetOptions<'_>,
    ) -> Result<Option<Vec<Bytes>>, Error> {
        let ctx = self.ctx();
        match self.resolver.resolve(key).await? {
            Some(loc) => read_location_ranges(&ctx, key, loc, ranges, opts).await,
            None => match self.unresolved {
                Unresolved::Missing => Ok(None),
                Unresolved::PassThrough => {
                    read_store_whole_ranges(&ctx, key, key, ranges, opts).await
                }
            },
        }
    }

    fn get_many<'a>(
        &'a self,
        keys: &'a [&'a str],
        concurrency: usize,
    ) -> impl Future<Output = Result<Vec<Option<Bytes>>, Error>> + MaybeSend {
        get_many_via(self, keys, concurrency)
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> impl Future<Output = Result<Option<Vec<String>>, Error>> + MaybeSend {
        self.inner.list_dir(prefix)
    }

    fn get_external<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        get_external_via(self, uri, opts)
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        ranges: &'a [ByteRange],
    ) -> impl Future<Output = Result<Option<Vec<Bytes>>, Error>> + MaybeSend {
        get_external_ranges_via(self, uri, ranges)
    }
}

#[cfg(test)]
mod tests;
