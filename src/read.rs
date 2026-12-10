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
//! - **Empty ranges.** A zero-length range inside a location of known extent returns empty bytes
//!   without a backend call.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::Arc;

use bytes::Bytes;
use futures_util::stream::{self, StreamExt, TryStreamExt};

use crate::error::{Error, ErrorKind};
use crate::limits::ReadLimits;
use crate::policy::{AuthorizedUri, EndpointPolicy};
use crate::store::{
    ByteRange, ChunkLocation, ChunkResolver, GetOptions, GetRange, GetResult, Origin, Store,
    StoreFuture, check_len,
};

/// Everything the pipeline needs besides the resolver.
#[derive(Clone, Copy)]
pub(crate) struct ReadCtx<'a> {
    pub(crate) backing: &'a dyn Store,
    pub(crate) origin: Origin,
    pub(crate) policy: &'a EndpointPolicy,
    pub(crate) limits: &'a ReadLimits,
}

impl ReadCtx<'_> {
    fn cap(&self, opts: &GetOptions<'_>) -> u64 {
        let cap = u64::try_from(self.limits.max_chunk_bytes()).unwrap_or(u64::MAX);
        opts.max_bytes.map_or(cap, |m| m.min(cap))
    }

    fn authorize(&self, uri: &str) -> Result<AuthorizedUri, Error> {
        self.policy.authorize(self.origin, uri)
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

    async fn get(
        &self,
        ctx: &ReadCtx<'_>,
        opts: GetOptions<'_>,
    ) -> Result<Option<GetResult>, Error> {
        match self {
            Self::Store(k) => ctx.backing.get(k, opts).await,
            Self::External(u) => ctx.backing.get_external(u, opts).await,
        }
    }

    async fn get_ranges(
        &self,
        ctx: &ReadCtx<'_>,
        ranges: &[ByteRange],
        opts: GetOptions<'_>,
    ) -> Result<Option<Vec<Bytes>>, Error> {
        match self {
            Self::Store(k) => ctx.backing.get_ranges(k, ranges, opts).await,
            // `get_external_ranges` carries no validator, so honour `if_match` range by range.
            Self::External(u) if opts.if_match.is_some() => {
                let mut out = Vec::with_capacity(ranges.len());
                for r in ranges {
                    let req = opts.with_range(GetRange::Bounded(*r));
                    match ctx.backing.get_external(u, req).await? {
                        Some(res) => out.push(res.bytes),
                        None => return Ok(None),
                    }
                }
                Ok(Some(out))
            }
            Self::External(u) => ctx.backing.get_external_ranges(u, ranges).await,
        }
    }
}

/// Read a slice of known extent from a store key or an external target.
async fn read_slice(
    ctx: &ReadCtx<'_>,
    key: &str,
    target: Target<'_>,
    slice: ByteRange,
    opts: GetOptions<'_>,
    cap: u64,
) -> Result<Option<GetResult>, Error> {
    let sub = sub_range(key, slice.len(), opts.range)?;
    check_cap(key, sub.len(), cap)?;
    if sub.is_empty() {
        return Ok(Some(
            GetResult::new(Bytes::new()).with_total_size(slice.len()),
        ));
    }
    let abs = absolute(slice, sub);
    let req = GetOptions {
        range: Some(GetRange::Bounded(abs)),
        if_match: opts.if_match,
        max_bytes: Some(cap),
    };
    let name = target.name();
    let res = target
        .get(ctx, req)
        .await
        .map_err(|e| target_error(key, name, e))?
        .ok_or_else(|| missing_target(key, name))?;
    let bytes = check_len(name, res.bytes, abs.len()).map_err(|e| e.with_key(key))?;
    Ok(Some(GetResult {
        bytes,
        total_size: Some(slice.len()),
        validator: res.validator,
    }))
}

/// Read `loc` (the resolution of logical `key`) honouring `opts`.
pub(crate) async fn read_location(
    ctx: &ReadCtx<'_>,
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
        } => {
            if let Some(GetRange::Bounded(r)) = opts.range {
                check_cap(key, r.len(), cap)?;
            }
            let Some(res) = ctx
                .backing
                .get(&skey, opts.with_max_bytes(cap))
                .await
                .map_err(|e| e.or_key(&skey))?
            else {
                return Ok(None);
            };
            finish_whole(key, res, opts.range, cap).map(Some)
        }
        ChunkLocation::Store {
            key: skey,
            range: Some(slice),
        } => read_slice(ctx, key, Target::Store(&skey), slice, opts, cap).await,
        ChunkLocation::External { uri, range } => {
            let auth = ctx.authorize(&uri)?;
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
                        .map_err(|e| target_error(key, &uri, e))?
                        .ok_or_else(|| missing_target(key, &uri))?;
                    finish_whole(key, res, opts.range, cap).map(Some)
                }
            }
        }
    }
}

/// Read `ranges` of a slice of known extent, skipping the backend for empty ranges.
async fn read_slice_ranges(
    ctx: &ReadCtx<'_>,
    key: &str,
    target: Target<'_>,
    slice: ByteRange,
    ranges: &[ByteRange],
    opts: GetOptions<'_>,
) -> Result<Vec<Bytes>, Error> {
    let mut absolute_ranges = Vec::with_capacity(ranges.len());
    for &r in ranges {
        let sub = sub_range(key, slice.len(), Some(GetRange::Bounded(r)))?;
        absolute_ranges.push(absolute(slice, sub));
    }
    let wanted: Vec<ByteRange> = absolute_ranges
        .iter()
        .copied()
        .filter(|r| !r.is_empty())
        .collect();
    let mut fetched = if wanted.is_empty() {
        Vec::new()
    } else {
        let name = target.name();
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

/// Read several `ranges` of `loc` (the resolution of logical `key`), in caller order.
pub(crate) async fn read_location_ranges(
    ctx: &ReadCtx<'_>,
    key: &str,
    loc: ChunkLocation,
    ranges: &[ByteRange],
    opts: GetOptions<'_>,
) -> Result<Option<Vec<Bytes>>, Error> {
    // Same refusal order as `read_location`: authorization, then bounds of a known extent,
    // then the byte cap. (Authorization is a pure policy check, so repeating it below is cheap.)
    let extent = match &loc {
        ChunkLocation::Inline(bytes) => Some(bytes.len() as u64),
        ChunkLocation::Store {
            range: Some(slice), ..
        } => Some(slice.len()),
        ChunkLocation::External { uri, range } => {
            ctx.authorize(uri)?;
            range.map(|slice| slice.len())
        }
        _ => None,
    };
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
            let auth = ctx.authorize(&uri)?;
            match range {
                Some(slice) => {
                    read_slice_ranges(ctx, key, Target::External(&auth), slice, ranges, opts)
                        .await
                        .map(Some)
                }
                None => {
                    let got = ctx
                        .backing
                        .get_external_ranges(&auth, ranges)
                        .await
                        .map_err(|e| target_error(key, &uri, e))?
                        .ok_or_else(|| missing_target(key, &uri))?;
                    check_batch(&uri, got, ranges)
                        .map(Some)
                        .map_err(|e| e.with_key(key))
                }
            }
        }
    }
}

type Group = Vec<(usize, ByteRange)>;

/// Read whole chunks for `keys` in caller order: one batched resolution, store slices coalesced
/// per backing key, external slices coalesced per authorized target, everything else through
/// [`read_location`]. Every authorization and cap check happens before the first backend read.
pub(crate) async fn read_many(
    ctx: &ReadCtx<'_>,
    resolver: &(impl ChunkResolver + ?Sized),
    keys: &[String],
    concurrency: NonZeroUsize,
) -> Result<Vec<Option<Bytes>>, Error> {
    if keys.is_empty() {
        return Ok(Vec::new());
    }
    let locs = resolver.resolve_many(keys).await?;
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
    let mut singles: Vec<(usize, ChunkLocation)> = Vec::new();
    let mut store_groups: BTreeMap<String, Group> = BTreeMap::new();
    let mut external_groups: BTreeMap<Arc<str>, (AuthorizedUri, Group)> = BTreeMap::new();

    for (slot, loc) in locs.into_iter().enumerate() {
        let key = keys[slot].as_str();
        match loc {
            None => {}
            Some(ChunkLocation::Inline(bytes)) => {
                check_cap(key, bytes.len() as u64, cap)?;
                out[slot] = Some(bytes);
            }
            Some(ChunkLocation::Store {
                key: skey,
                range: Some(r),
            }) => {
                check_cap(key, r.len(), cap)?;
                if r.is_empty() {
                    out[slot] = Some(Bytes::new());
                } else {
                    store_groups.entry(skey).or_default().push((slot, r));
                }
            }
            Some(ChunkLocation::External {
                uri,
                range: Some(r),
            }) => {
                let auth = match external_groups.get(&uri) {
                    Some((auth, _)) => auth.clone(),
                    None => ctx.authorize(&uri)?,
                };
                check_cap(key, r.len(), cap)?;
                if r.is_empty() {
                    out[slot] = Some(Bytes::new());
                } else {
                    external_groups
                        .entry(uri)
                        .or_insert_with(|| (auth, Vec::new()))
                        .1
                        .push((slot, r));
                }
            }
            Some(loc) => {
                if let ChunkLocation::External { uri, .. } = &loc {
                    ctx.authorize(uri)?;
                }
                singles.push((slot, loc));
            }
        }
    }

    let fill = |out: &mut Vec<Option<Bytes>>, items: Vec<(usize, Option<Bytes>)>| {
        for (slot, bytes) in items {
            out[slot] = bytes;
        }
    };

    let results: Vec<Vec<(usize, Option<Bytes>)>> = stream::iter(singles)
        .map(|(slot, loc)| async move {
            let res = read_location(ctx, &keys[slot], loc, GetOptions::default()).await?;
            Ok::<_, Error>(vec![(slot, res.map(|r| r.bytes))])
        })
        .buffer_unordered(concurrency.get())
        .try_collect()
        .await?;
    results.into_iter().for_each(|items| fill(&mut out, items));

    let opts = GetOptions::default().with_max_bytes(cap);
    let results: Vec<Vec<(usize, Option<Bytes>)>> = stream::iter(store_groups)
        .map(|(skey, items)| async move {
            let first = keys[items[0].0].as_str();
            let wanted: Vec<ByteRange> = items.iter().map(|&(_, r)| r).collect();
            let got = ctx
                .backing
                .get_ranges(&skey, &wanted, opts)
                .await
                .map_err(|e| target_error(first, &skey, e))?
                .ok_or_else(|| missing_target(first, &skey))?;
            let got = check_batch(&skey, got, &wanted).map_err(|e| e.with_key(first))?;
            Ok::<_, Error>(
                items
                    .iter()
                    .map(|&(s, _)| s)
                    .zip(got.into_iter().map(Some))
                    .collect(),
            )
        })
        .buffer_unordered(concurrency.get())
        .try_collect()
        .await?;
    results.into_iter().for_each(|items| fill(&mut out, items));

    let results: Vec<Vec<(usize, Option<Bytes>)>> = stream::iter(external_groups)
        .map(|(uri, (auth, items))| async move {
            let first = keys[items[0].0].as_str();
            let wanted: Vec<ByteRange> = items.iter().map(|&(_, r)| r).collect();
            let got = ctx
                .backing
                .get_external_ranges(&auth, &wanted)
                .await
                .map_err(|e| target_error(first, &uri, e))?
                .ok_or_else(|| missing_target(first, &uri))?;
            let got = check_batch(&uri, got, &wanted).map_err(|e| e.with_key(first))?;
            Ok::<_, Error>(
                items
                    .iter()
                    .map(|&(s, _)| s)
                    .zip(got.into_iter().map(Some))
                    .collect(),
            )
        })
        .buffer_unordered(concurrency.get())
        .try_collect()
        .await?;
    results.into_iter().for_each(|items| fill(&mut out, items));

    Ok(out)
}

/// The pieces a virtual store hands the pipeline. Implemented by every virtual store so their
/// [`Store`] impls are thin calls into the functions below.
pub(crate) trait VirtualParts: ChunkResolver {
    fn ctx(&self) -> ReadCtx<'_>;
}

pub(crate) fn get_via<'a, T: VirtualParts + ?Sized>(
    this: &'a T,
    key: &'a str,
    opts: GetOptions<'a>,
) -> StoreFuture<'a, Option<GetResult>> {
    Box::pin(async move {
        let Some(loc) = this.resolve(key).await? else {
            return Ok(None);
        };
        read_location(&this.ctx(), key, loc, opts).await
    })
}

pub(crate) fn get_ranges_via<'a, T: VirtualParts + ?Sized>(
    this: &'a T,
    key: &'a str,
    ranges: &'a [ByteRange],
    opts: GetOptions<'a>,
) -> StoreFuture<'a, Option<Vec<Bytes>>> {
    Box::pin(async move {
        let Some(loc) = this.resolve(key).await? else {
            return Ok(None);
        };
        read_location_ranges(&this.ctx(), key, loc, ranges, opts).await
    })
}

pub(crate) fn get_many_via<'a, T: VirtualParts + ?Sized>(
    this: &'a T,
    keys: &'a [String],
    concurrency: NonZeroUsize,
) -> StoreFuture<'a, Vec<Option<Bytes>>> {
    Box::pin(async move { read_many(&this.ctx(), this, keys, concurrency).await })
}

/// A virtual store's own `get_external`: re-authorize under this store's policy (the capability
/// may have been minted by a more permissive one), cap, and forward to the backing store.
pub(crate) fn get_external_via<'a, T: VirtualParts + ?Sized>(
    this: &'a T,
    uri: &'a AuthorizedUri,
    opts: GetOptions<'a>,
) -> StoreFuture<'a, Option<GetResult>> {
    Box::pin(async move {
        let ctx = this.ctx();
        let auth = ctx.authorize(uri.as_str())?;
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
    })
}

pub(crate) fn get_external_ranges_via<'a, T: VirtualParts + ?Sized>(
    this: &'a T,
    uri: &'a AuthorizedUri,
    ranges: &'a [ByteRange],
) -> StoreFuture<'a, Option<Vec<Bytes>>> {
    Box::pin(async move {
        let ctx = this.ctx();
        let auth = ctx.authorize(uri.as_str())?;
        let cap = ctx.cap(&GetOptions::default());
        for r in ranges {
            check_cap(uri.as_str(), r.len(), cap)?;
        }
        match ctx.backing.get_external_ranges(&auth, ranges).await? {
            None => Ok(None),
            Some(got) => check_batch(uri.as_str(), got, ranges).map(Some),
        }
    })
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
/// use zarr_virtual::{
///     ChunkLocation, ChunkResolver, EndpointPolicy, GetOptions, MemoryStore, ReadLimits, Store,
///     StoreFuture, Unresolved, VirtualStore,
/// };
///
/// struct Renamer;
/// impl ChunkResolver for Renamer {
///     fn resolve<'a>(&'a self, key: &'a str) -> StoreFuture<'a, Option<ChunkLocation>> {
///         let loc = (key == "a/0").then(|| ChunkLocation::Store { key: "blob".into(), range: None });
///         Box::pin(async move { Ok(loc) })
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
    pub fn inner(&self) -> &S {
        &self.inner
    }

    /// The resolver.
    pub fn resolver(&self) -> &R {
        &self.resolver
    }

    /// What happens to keys the resolver does not know.
    pub fn unresolved(&self) -> Unresolved {
        self.unresolved
    }

    /// The endpoint policy applied to external targets.
    pub fn policy(&self) -> &EndpointPolicy {
        &self.policy
    }

    /// The read limits.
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
                key: key.to_string(),
                range: None,
            }),
        }
    }
}

/// Resolution as the wrapper sees it: the inner resolver, with [`Unresolved`] applied. Single-key
/// reads and batches both go through this, so they agree on unknown keys.
impl<S: Store, R: ChunkResolver> ChunkResolver for VirtualStore<S, R> {
    fn resolve<'a>(&'a self, key: &'a str) -> StoreFuture<'a, Option<ChunkLocation>> {
        Box::pin(async move {
            let loc = self.resolver.resolve(key).await?;
            Ok(self.fallback(key, loc))
        })
    }

    fn resolve_many<'a>(
        &'a self,
        keys: &'a [String],
    ) -> StoreFuture<'a, Vec<Option<ChunkLocation>>> {
        Box::pin(async move {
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
        })
    }
}

impl<S: Store, R: ChunkResolver> VirtualParts for VirtualStore<S, R> {
    fn ctx(&self) -> ReadCtx<'_> {
        ReadCtx {
            backing: &self.inner,
            origin: self.inner.origin(),
            policy: &self.policy,
            limits: &self.limits,
        }
    }
}

impl<S: Store, R: ChunkResolver> Store for VirtualStore<S, R> {
    fn get<'a>(&'a self, key: &'a str, opts: GetOptions<'a>) -> StoreFuture<'a, Option<GetResult>> {
        get_via(self, key, opts)
    }

    fn origin(&self) -> Origin {
        self.inner.origin()
    }

    fn get_ranges<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [ByteRange],
        opts: GetOptions<'a>,
    ) -> StoreFuture<'a, Option<Vec<Bytes>>> {
        get_ranges_via(self, key, ranges, opts)
    }

    fn get_many<'a>(
        &'a self,
        keys: &'a [String],
        concurrency: NonZeroUsize,
    ) -> StoreFuture<'a, Vec<Option<Bytes>>> {
        get_many_via(self, keys, concurrency)
    }

    fn list_dir<'a>(&'a self, prefix: &'a str) -> StoreFuture<'a, Option<Vec<String>>> {
        self.inner.list_dir(prefix)
    }

    fn get_external<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        opts: GetOptions<'a>,
    ) -> StoreFuture<'a, Option<GetResult>> {
        get_external_via(self, uri, opts)
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        ranges: &'a [ByteRange],
    ) -> StoreFuture<'a, Option<Vec<Bytes>>> {
        get_external_ranges_via(self, uri, ranges)
    }
}

#[cfg(test)]
mod tests;
