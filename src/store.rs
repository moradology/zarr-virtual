//! The [`Store`] trait transport authors implement, its request and response types, and the
//! [`ChunkResolver`] seam virtual stores are built on.
//!
//! The crate performs no I/O itself: all bytes arrive through a caller-provided [`Store`].

use std::fmt;
use std::future::{self, Future};
use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;

use bytes::Bytes;
use futures_util::stream::{self, StreamExt, TryStreamExt};

use crate::error::{Error, ErrorKind};
use crate::policy::AuthorizedUri;

/// `Send` on native targets; no bound at all on `wasm32`.
///
/// Browser transports (`fetch` futures, `JsValue`s) are `!Send`, so on `wasm32` this trait and
/// [`MaybeSync`] relax to blanket-implemented markers and [`Store`] / [`ChunkResolver`] futures
/// drop their `Send` bound. Code that must compile for both should bound on these markers rather
/// than on `Send`.
#[cfg(not(target_arch = "wasm32"))]
pub trait MaybeSend: Send {}
#[cfg(not(target_arch = "wasm32"))]
impl<T: Send + ?Sized> MaybeSend for T {}
/// `Send` on native targets; no bound at all on `wasm32`.
///
/// Browser transports (`fetch` futures, `JsValue`s) are `!Send`, so on `wasm32` this trait and
/// [`MaybeSync`] relax to blanket-implemented markers and [`Store`] / [`ChunkResolver`] futures
/// drop their `Send` bound. Code that must compile for both should bound on these markers rather
/// than on `Send`.
#[cfg(target_arch = "wasm32")]
pub trait MaybeSend {}
#[cfg(target_arch = "wasm32")]
impl<T: ?Sized> MaybeSend for T {}

/// `Sync` on native targets; no bound at all on `wasm32` (see [`MaybeSend`]).
#[cfg(not(target_arch = "wasm32"))]
pub trait MaybeSync: Sync {}
#[cfg(not(target_arch = "wasm32"))]
impl<T: Sync + ?Sized> MaybeSync for T {}
/// `Sync` on native targets; no bound at all on `wasm32` (see [`MaybeSend`]).
#[cfg(target_arch = "wasm32")]
pub trait MaybeSync {}
#[cfg(target_arch = "wasm32")]
impl<T: ?Sized> MaybeSync for T {}

/// Boxed future type used for dynamic dispatch (for example inside [`DynStore`] and
/// [`DynChunkResolver`]).
///
/// The future is `Send` on native targets and carries no `Send` bound on `wasm32` (see
/// [`MaybeSend`]). It resolves to `Result<T, Error>`.
#[cfg(not(target_arch = "wasm32"))]
pub type StoreFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T, Error>> + Send + 'a>>;
/// Boxed future type used for dynamic dispatch (for example inside [`DynStore`] and
/// [`DynChunkResolver`]).
///
/// The future is `Send` on native targets and carries no `Send` bound on `wasm32` (see
/// [`MaybeSend`]). It resolves to `Result<T, Error>`.
#[cfg(target_arch = "wasm32")]
pub type StoreFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T, Error>> + 'a>>;

/// A non-empty or empty byte span `[offset, offset + len)` whose end is guaranteed to fit in a
/// `u64`.
///
/// Prefer [`ByteRange::from_offset_len`] (`(offset, len)`), [`ByteRange::from_bounds`]
/// (`[start, end)`), or [`TryFrom<Range<u64>>`] (`(start..end).try_into()`) so the parameter
/// convention is unambiguous at call sites.
///
/// ```
/// use zarr_virtual::{ByteRange, ErrorKind};
///
/// let r = ByteRange::from_offset_len(10, 5).unwrap();
/// assert_eq!((r.offset(), r.len(), r.end()), (10, 5, 15));
/// assert_eq!(ByteRange::try_from(10..15).unwrap(), r);
/// assert_eq!(r.to_string(), "10..15");
/// assert_eq!(ByteRange::from_offset_len(u64::MAX, 1).unwrap_err().kind(), ErrorKind::InvalidInput);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ByteRange {
    offset: u64,
    len: u64,
}

impl ByteRange {
    /// A range of `len` bytes starting at `offset`; [`ErrorKind::InvalidInput`] if
    /// `offset + len` overflows `u64`.
    ///
    /// Prefer this over [`Self::new`] when you want the `(offset, len)` convention explicit at the
    /// call site, or [`Self::from_bounds`] / `ByteRange::try_from(start..end)` for half-open
    /// `[start, end)` bounds.
    #[inline]
    pub fn from_offset_len(offset: u64, len: u64) -> Result<Self, Error> {
        if offset.checked_add(len).is_none() {
            return Err(Error::invalid_input(format!(
                "byte range {offset}+{len} overflows u64"
            )));
        }
        Ok(Self { offset, len })
    }

    /// Alias for [`Self::from_offset_len`]: a range of `len` bytes starting at `offset`.
    #[inline]
    pub fn new(offset: u64, len: u64) -> Result<Self, Error> {
        Self::from_offset_len(offset, len)
    }

    /// The half-open range `[start, end)`; [`ErrorKind::InvalidInput`] if `start > end`.
    #[inline]
    pub fn from_bounds(start: u64, end: u64) -> Result<Self, Error> {
        if start > end {
            return Err(Error::invalid_input(format!(
                "byte range {start}..{end} is reversed"
            )));
        }
        Ok(Self {
            offset: start,
            len: end - start,
        })
    }

    /// First byte of the range.
    #[inline]
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Number of bytes in the range.
    #[inline]
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether the range covers zero bytes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// One past the last byte of the range.
    #[inline]
    pub fn end(&self) -> u64 {
        // Cannot overflow: checked at construction.
        self.offset + self.len
    }
}

impl fmt::Display for ByteRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}..{}", self.offset, self.end())
    }
}

impl From<ByteRange> for Range<u64> {
    /// The half-open `offset..end` range.
    #[inline]
    fn from(r: ByteRange) -> Self {
        r.offset()..r.end()
    }
}

impl TryFrom<Range<u64>> for ByteRange {
    type Error = Error;

    #[inline]
    fn try_from(range: Range<u64>) -> Result<Self, Error> {
        Self::from_bounds(range.start, range.end)
    }
}

/// Which bytes of an object a [`Store::get`] should return.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GetRange {
    /// Exactly the bytes of the range. A range that extends past the end of the object is an
    /// [`ErrorKind::InvalidInput`] error, never a short read.
    Bounded(ByteRange),
    /// The last `n` bytes, or the whole object when it is shorter. The response must report
    /// [`GetResult::total_size`]. `Suffix(0)` is a size probe.
    Suffix(u64),
}

impl From<ByteRange> for GetRange {
    #[inline]
    fn from(range: ByteRange) -> Self {
        Self::Bounded(range)
    }
}

/// Options for one [`Store::get`] request.
///
/// ```
/// use zarr_virtual::{ByteRange, GetOptions, GetRange};
///
/// let opts = GetOptions::default()
///     .with_range(GetRange::Bounded(ByteRange::new(0, 16).unwrap()))
///     .with_if_match("\"etag-1\"")
///     .with_max_bytes(1 << 20);
/// assert_eq!(opts.if_match, Some("\"etag-1\""));
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct GetOptions<'a> {
    /// The bytes to return; `None` reads the whole object.
    pub range: Option<GetRange>,
    /// Revision validator (for example an HTTP `ETag`) the object must still match. On mismatch
    /// a store returns [`ErrorKind::SourceChanged`]. Stores that cannot check validators ignore
    /// it.
    pub if_match: Option<&'a str>,
    /// Last-modified timestamp (seconds since Unix epoch) the object must not have been modified
    /// after (for example HTTP `If-Unmodified-Since` or Icechunk `checksum_last_modified`). On
    /// mismatch a store returns [`ErrorKind::SourceChanged`]. Stores that cannot check timestamps
    /// ignore it.
    pub if_unmodified_since: Option<u64>,
    /// Upper bound on the bytes the response may carry. A store should refuse early (for example
    /// from `Content-Length`) or abort the transfer once it is exceeded, returning
    /// [`ErrorKind::LimitExceeded`]; virtual stores check it again on what comes back.
    pub max_bytes: Option<u64>,
}

impl<'a> GetOptions<'a> {
    /// Set [`Self::range`].
    #[must_use]
    #[inline]
    pub fn with_range(mut self, range: GetRange) -> Self {
        self.range = Some(range);
        self
    }

    /// Set [`Self::range`] to a bounded range of `len` bytes starting at `offset`.
    ///
    /// Fails with [`ErrorKind::InvalidInput`] if `offset + len` overflows `u64`.
    #[inline]
    pub fn with_bounded_range(mut self, offset: u64, len: u64) -> Result<Self, Error> {
        self.range = Some(GetRange::Bounded(ByteRange::from_offset_len(offset, len)?));
        Ok(self)
    }

    /// Set [`Self::if_match`].
    #[must_use]
    #[inline]
    pub fn with_if_match(mut self, validator: &'a str) -> Self {
        self.if_match = Some(validator);
        self
    }

    /// Set [`Self::if_unmodified_since`].
    #[must_use]
    #[inline]
    pub fn with_if_unmodified_since(mut self, unix_secs: u64) -> Self {
        self.if_unmodified_since = Some(unix_secs);
        self
    }

    /// Set [`Self::max_bytes`].
    #[must_use]
    #[inline]
    pub fn with_max_bytes(mut self, max_bytes: u64) -> Self {
        self.max_bytes = Some(max_bytes);
        self
    }
}

/// The response to a [`Store::get`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GetResult {
    /// The requested bytes.
    pub bytes: Bytes,
    /// Total size of the object, when the store knows it. Required for [`GetRange::Suffix`]
    /// reads.
    pub total_size: Option<u64>,
    /// Revision validator (for example an HTTP `ETag`) captured with the bytes, for later
    /// [`GetOptions::if_match`] reads.
    pub validator: Option<String>,
}

impl GetResult {
    /// A result carrying `bytes`, with no size or validator.
    #[inline]
    pub fn new(bytes: impl Into<Bytes>) -> Self {
        Self {
            bytes: bytes.into(),
            total_size: None,
            validator: None,
        }
    }

    /// Set [`Self::total_size`].
    #[must_use]
    #[inline]
    pub fn with_total_size(mut self, total_size: u64) -> Self {
        self.total_size = Some(total_size);
        self
    }

    /// Set [`Self::validator`].
    #[must_use]
    #[inline]
    pub fn with_validator(mut self, validator: impl Into<String>) -> Self {
        self.validator = Some(validator.into());
        self
    }
}

/// Where a store's data comes from, which decides what its manifests may point at.
///
/// A [`Remote`](Self::Remote) store never resolves targets to local paths, `file://` URIs, or
/// unknown schemes, whatever the [`EndpointPolicy`](crate::EndpointPolicy) says.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Origin {
    /// Local data (a filesystem, an in-memory store). Manifests may name local paths, subject
    /// to [`LocalTargets`](crate::LocalTargets).
    Local,
    /// Network data (HTTP, an object store).
    Remote,
}

/// Minimal async read-only object store: the one trait transport authors implement.
///
/// Only [`get`](Self::get) and [`origin`](Self::origin) are required. Keys are relative to the
/// store root, forward-slash separated, without a leading `/`. Override the provided methods to
/// coalesce ranges, list directories, or serve external (virtual chunk) targets.
///
/// Every async method returns an unboxed `impl Future + MaybeSend` so generic callers monomorphize
/// without heap-allocating futures. When you need heterogeneous stores behind one concrete type,
/// wrap them in [`DynStore`].
pub trait Store: MaybeSend + MaybeSync {
    /// Read `key`, honouring [`GetOptions`]. `Ok(None)` means the object does not exist.
    fn get<'a>(
        &'a self,
        key: &'a str,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend;

    /// Read the whole object at `key`; `Ok(None)` means it does not exist.
    ///
    /// Shorthand for [`get`](Self::get) with default [`GetOptions`], returning just the bytes.
    ///
    /// ```
    /// # use zarr_virtual::{MemoryStore, Store};
    /// # futures_executor::block_on(async {
    /// let mem = MemoryStore::from([("a/b", "hi")]);
    /// assert_eq!(mem.read("a/b").await?.as_deref(), Some(&b"hi"[..]));
    /// assert_eq!(mem.read("missing").await?, None);
    /// # Ok::<(), zarr_virtual::Error>(())
    /// # }).unwrap();
    /// ```
    fn read<'a>(
        &'a self,
        key: &'a str,
    ) -> impl Future<Output = Result<Option<Bytes>, Error>> + MaybeSend {
        async move { Ok(self.get(key, GetOptions::default()).await?.map(|r| r.bytes)) }
    }

    /// Whether this store's data is local or remote. Network transports return
    /// [`Origin::Remote`]; there is deliberately no default.
    fn origin(&self) -> Origin;

    /// Read several ranges of `key`, in caller order. `Ok(None)` means the object does not exist.
    ///
    /// [`GetOptions::range`] is ignored; `if_match` and `max_bytes` apply to every range. The
    /// default issues one bounded [`get`](Self::get) per range (four at a time); remote backends
    /// override it to coalesce adjacent ranges into fewer requests.
    ///
    /// When `ranges` is empty, implementations may return `Ok(Some(Vec::new()))` without querying
    /// the backend for target existence or validators (virtual stores still resolve `key` and
    /// authorize external targets first).
    fn get_ranges<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [ByteRange],
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<Vec<Bytes>>, Error>> + MaybeSend {
        async move {
            // Index rather than iterate `ranges` so the future stays `Send` (rust-lang/rust#102211).
            let results: Vec<Option<GetResult>> = stream::iter(0..ranges.len())
                .map(|i| self.get(key, opts.with_range(GetRange::Bounded(ranges[i]))))
                .buffered(4)
                .try_collect()
                .await?;
            let mut out = Vec::with_capacity(results.len());
            for (res, r) in results.into_iter().zip(ranges) {
                let Some(res) = res else { return Ok(None) };
                out.push(check_len(key, res.bytes, r.len())?);
            }
            Ok(Some(out))
        }
    }

    /// Read whole objects for `keys`, in caller order, at most `concurrency` at a time (values of
    /// `0` are treated as `1`). Missing keys are `None`.
    ///
    /// Virtual stores override this to resolve every key in one batch, coalesce external ranges
    /// per target, and enforce the same limits and policies as [`get`](Self::get).
    fn get_many<'a>(
        &'a self,
        keys: &'a [&'a str],
        concurrency: usize,
    ) -> impl Future<Output = Result<Vec<Option<Bytes>>, Error>> + MaybeSend {
        async move {
            // Index rather than iterate `keys` so the future stays `Send` (rust-lang/rust#102211).
            stream::iter(0..keys.len())
                .map(|i| async move {
                    let res = self.get(keys[i], GetOptions::default()).await?;
                    Ok::<_, Error>(res.map(|r| r.bytes))
                })
                .buffered(concurrency.max(1))
                .try_collect()
                .await
        }
    }

    /// Names of **both** immediate leaf objects and immediate sub-directories directly under
    /// `prefix` (`""` for the root), without leading or trailing `/`, sorted. `Ok(None)` when the
    /// store cannot list.
    ///
    /// **Important for object-store adapters:** do not return only common prefixes
    /// (sub-directories). Both hierarchy discovery (looking for leaf metadata files such as
    /// `"zarr.json"` / `".zarray"`) and Icechunk v1 branch resolution (calling
    /// `list_dir("refs/branch.<name>")` to find leaf `.json` sequence files like `"0001.json"`)
    /// require immediate leaf object names alongside immediate sub-directory names.
    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> impl Future<Output = Result<Option<Vec<String>>, Error>> + MaybeSend {
        let _ = prefix;
        future::ready(Ok(None))
    }

    /// Read an external target that a manifest resolved to and the
    /// [`EndpointPolicy`](crate::EndpointPolicy) authorized. `Ok(None)` means the object does not
    /// exist.
    ///
    /// **URI encoding.** For `file://` targets the path is a *literal* filesystem path, never
    /// percent-encoded: `file:///data/a b.bin` names the file `a b.bin`, and
    /// `file:///data/a%20b.bin` names the file `a%20b.bin`. Kerchunk references are passed through
    /// as written (fsspec treats them literally); Icechunk stores `file://` locations
    /// URL-encoded (`file:///data/a%20b.bin` for `a b.bin`), so `IcechunkStore` percent-decodes
    /// their path exactly once before authorization. Adapters must therefore not decode `file://`
    /// paths again. Other schemes (`s3://`, `gs://`, `http(s)://`, ...) are passed through exactly
    /// as the manifest stores them.
    ///
    /// The default refuses with [`ErrorKind::Unsupported`]. Network adapters must still check
    /// the *resolved* address of every connection with
    /// [`is_private_network_addr`](crate::policy::is_private_network_addr) and authorize each
    /// redirect hop with [`EndpointPolicy::authorize_redirect`](crate::EndpointPolicy::authorize_redirect)
    /// (or not follow redirects).
    fn get_external<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        let _ = opts;
        future::ready(Err(Error::new(
            ErrorKind::Unsupported,
            "this store does not read external targets",
        )
        .with_key(uri.as_str())))
    }

    /// Read several ranges of an authorized external target, in caller order. The default issues
    /// one bounded [`get_external`](Self::get_external) per range.
    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        ranges: &'a [ByteRange],
    ) -> impl Future<Output = Result<Option<Vec<Bytes>>, Error>> + MaybeSend {
        async move {
            // Index rather than iterate `ranges` so the future stays `Send` (rust-lang/rust#102211).
            let results: Vec<Option<GetResult>> = stream::iter(0..ranges.len())
                .map(|i| {
                    let opts = GetOptions::default().with_range(GetRange::Bounded(ranges[i]));
                    self.get_external(uri, opts)
                })
                .buffered(4)
                .try_collect()
                .await?;
            let mut out = Vec::with_capacity(results.len());
            for (res, r) in results.into_iter().zip(ranges) {
                let Some(res) = res else { return Ok(None) };
                out.push(check_len(uri.as_str(), res.bytes, r.len())?);
            }
            Ok(Some(out))
        }
    }
}

/// Reject a read whose payload is not exactly `expected` bytes long.
pub(crate) fn check_len(key: &str, bytes: Bytes, expected: u64) -> Result<Bytes, Error> {
    if bytes.len() as u64 != expected {
        return Err(Error::new(
            ErrorKind::Backend,
            format!(
                "store returned {} bytes for a {expected}-byte range",
                bytes.len()
            ),
        )
        .with_key(key));
    }
    Ok(bytes)
}

macro_rules! forward_store {
    ($($ty:ty),+) => {$(
        impl<T: Store + ?Sized> Store for $ty {
            fn get<'a>(
                &'a self,
                key: &'a str,
                opts: GetOptions<'a>,
            ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
                (**self).get(key, opts)
            }
            fn origin(&self) -> Origin {
                (**self).origin()
            }
            fn get_ranges<'a>(
                &'a self,
                key: &'a str,
                ranges: &'a [ByteRange],
                opts: GetOptions<'a>,
            ) -> impl Future<Output = Result<Option<Vec<Bytes>>, Error>> + MaybeSend {
                (**self).get_ranges(key, ranges, opts)
            }
            fn get_many<'a>(
                &'a self,
                keys: &'a [&'a str],
                concurrency: usize,
            ) -> impl Future<Output = Result<Vec<Option<Bytes>>, Error>> + MaybeSend {
                (**self).get_many(keys, concurrency)
            }
            fn list_dir<'a>(
                &'a self,
                prefix: &'a str,
            ) -> impl Future<Output = Result<Option<Vec<String>>, Error>> + MaybeSend {
                (**self).list_dir(prefix)
            }
            fn get_external<'a>(
                &'a self,
                uri: &'a AuthorizedUri,
                opts: GetOptions<'a>,
            ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
                (**self).get_external(uri, opts)
            }
            fn get_external_ranges<'a>(
                &'a self,
                uri: &'a AuthorizedUri,
                ranges: &'a [ByteRange],
            ) -> impl Future<Output = Result<Option<Vec<Bytes>>, Error>> + MaybeSend {
                (**self).get_external_ranges(uri, ranges)
            }
        }
    )+};
}

forward_store!(&T, Box<T>, Arc<T>);

trait ErasedStore: MaybeSend + MaybeSync {
    fn get<'a>(&'a self, key: &'a str, opts: GetOptions<'a>) -> StoreFuture<'a, Option<GetResult>>;
    fn origin(&self) -> Origin;
    fn get_ranges<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [ByteRange],
        opts: GetOptions<'a>,
    ) -> StoreFuture<'a, Option<Vec<Bytes>>>;
    fn get_many<'a>(
        &'a self,
        keys: &'a [&'a str],
        concurrency: usize,
    ) -> StoreFuture<'a, Vec<Option<Bytes>>>;
    fn list_dir<'a>(&'a self, prefix: &'a str) -> StoreFuture<'a, Option<Vec<String>>>;
    fn get_external<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        opts: GetOptions<'a>,
    ) -> StoreFuture<'a, Option<GetResult>>;
    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        ranges: &'a [ByteRange],
    ) -> StoreFuture<'a, Option<Vec<Bytes>>>;
}

impl<S: Store> ErasedStore for S {
    fn get<'a>(&'a self, key: &'a str, opts: GetOptions<'a>) -> StoreFuture<'a, Option<GetResult>> {
        Box::pin(Store::get(self, key, opts))
    }

    fn origin(&self) -> Origin {
        Store::origin(self)
    }

    fn get_ranges<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [ByteRange],
        opts: GetOptions<'a>,
    ) -> StoreFuture<'a, Option<Vec<Bytes>>> {
        Box::pin(Store::get_ranges(self, key, ranges, opts))
    }

    fn get_many<'a>(
        &'a self,
        keys: &'a [&'a str],
        concurrency: usize,
    ) -> StoreFuture<'a, Vec<Option<Bytes>>> {
        Box::pin(Store::get_many(self, keys, concurrency))
    }

    fn list_dir<'a>(&'a self, prefix: &'a str) -> StoreFuture<'a, Option<Vec<String>>> {
        Box::pin(Store::list_dir(self, prefix))
    }

    fn get_external<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        opts: GetOptions<'a>,
    ) -> StoreFuture<'a, Option<GetResult>> {
        Box::pin(Store::get_external(self, uri, opts))
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        ranges: &'a [ByteRange],
    ) -> StoreFuture<'a, Option<Vec<Bytes>>> {
        Box::pin(Store::get_external_ranges(self, uri, ranges))
    }
}

/// Type-erased, cheaply cloneable [`Store`] for dynamic dispatch.
///
/// Prefer generic `S: Store` on hot paths so calls monomorphize with zero future-boxing
/// allocations; wrap heterogeneous stores in `DynStore` when you need them in a single collection
/// or behind a non-generic boundary.
#[derive(Clone)]
pub struct DynStore(Arc<dyn ErasedStore>);

impl DynStore {
    /// Erase the concrete type of `store`.
    pub fn new<S: Store + 'static>(store: S) -> Self {
        Self(Arc::new(store))
    }
}

impl fmt::Debug for DynStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynStore")
            .field("origin", &self.0.origin())
            .finish_non_exhaustive()
    }
}

impl Store for DynStore {
    fn get<'a>(
        &'a self,
        key: &'a str,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        self.0.get(key, opts)
    }

    fn origin(&self) -> Origin {
        self.0.origin()
    }

    fn get_ranges<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [ByteRange],
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<Vec<Bytes>>, Error>> + MaybeSend {
        self.0.get_ranges(key, ranges, opts)
    }

    fn get_many<'a>(
        &'a self,
        keys: &'a [&'a str],
        concurrency: usize,
    ) -> impl Future<Output = Result<Vec<Option<Bytes>>, Error>> + MaybeSend {
        self.0.get_many(keys, concurrency)
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> impl Future<Output = Result<Option<Vec<String>>, Error>> + MaybeSend {
        self.0.list_dir(prefix)
    }

    fn get_external<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        self.0.get_external(uri, opts)
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        ranges: &'a [ByteRange],
    ) -> impl Future<Output = Result<Option<Vec<Bytes>>, Error>> + MaybeSend {
        self.0.get_external_ranges(uri, ranges)
    }
}

/// Manifest-pinned conditional validator for an external virtual chunk (e.g. Icechunk
/// `checksum_etag` / `checksum_last_modified`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChunkValidator {
    /// Expected ETag (`GetOptions::if_match`).
    Etag(Arc<str>),
    /// Expected last-modified upper bound in seconds since Unix epoch
    /// (`GetOptions::if_unmodified_since`).
    LastModified(u64),
}

/// Resolved location of a logical Zarr key (a chunk, a shard, or a metadata document).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChunkLocation {
    /// Bytes embedded in the manifest itself.
    Inline(Bytes),
    /// An object in the backing store. `range: None` is the whole object, and a missing object
    /// is a hole (`Ok(None)`). `range: Some` is a slice the manifest vouches for, so a missing
    /// object is an error.
    Store {
        /// Backing-store key.
        key: Arc<str>,
        /// Slice of the object, or `None` for all of it.
        range: Option<ByteRange>,
    },
    /// An external target (URL or path), read through [`Store::get_external`] once the
    /// [`EndpointPolicy`](crate::EndpointPolicy) authorizes it. A missing object is an error.
    External {
        /// Target URI as the manifest resolved it. `file://` paths are literal (Icechunk's
        /// percent-encoded `file://` locations are decoded once; see [`Store::get_external`]).
        uri: Arc<str>,
        /// Slice of the target, or `None` for all of it.
        range: Option<ByteRange>,
    },
    /// Like [`External`](Self::External), with a manifest condition forwarded to the backing store.
    ValidatedExternal {
        /// Target URI, subject to the same endpoint policy as [`External`](Self::External).
        uri: Arc<str>,
        /// Slice of the target, or `None` for all of it.
        range: Option<ByteRange>,
        /// Revision required by the manifest.
        validator: ChunkValidator,
    },
}

/// Async resolver translating logical Zarr keys (`"temp/0.0"`, `"elev/c/0/0"`,
/// `"zarr.json"`) into [`ChunkLocation`]s.
///
/// Methods return unboxed `impl Future + MaybeSend` so callers monomorphize with zero
/// future-boxing allocations. Use [`DynChunkResolver`] when dynamic dispatch is needed.
pub trait ChunkResolver: MaybeSend + MaybeSync {
    /// Resolve one key. `Ok(None)` always means "no such key": a chunk hole, to be filled with
    /// the array's fill value.
    fn resolve<'a>(
        &'a self,
        key: &'a str,
    ) -> impl Future<Output = Result<Option<ChunkLocation>, Error>> + MaybeSend;

    /// Resolve several keys, in caller order. Override to deduplicate work across a batch (for
    /// example one manifest fetch for many chunks).
    fn resolve_many<'a>(
        &'a self,
        keys: &'a [&'a str],
    ) -> impl Future<Output = Result<Vec<Option<ChunkLocation>>, Error>> + MaybeSend {
        async move {
            stream::iter(0..keys.len())
                .map(|i| self.resolve(keys[i]))
                .buffered(16)
                .try_collect()
                .await
        }
    }
}

macro_rules! forward_resolver {
    ($($ty:ty),+) => {$(
        impl<T: ChunkResolver + ?Sized> ChunkResolver for $ty {
            fn resolve<'a>(
                &'a self,
                key: &'a str,
            ) -> impl Future<Output = Result<Option<ChunkLocation>, Error>> + MaybeSend {
                (**self).resolve(key)
            }
            fn resolve_many<'a>(
                &'a self,
                keys: &'a [&'a str],
            ) -> impl Future<Output = Result<Vec<Option<ChunkLocation>>, Error>> + MaybeSend {
                (**self).resolve_many(keys)
            }
        }
    )+};
}

forward_resolver!(&T, Box<T>, Arc<T>);

trait ErasedChunkResolver: MaybeSend + MaybeSync {
    fn resolve<'a>(&'a self, key: &'a str) -> StoreFuture<'a, Option<ChunkLocation>>;
    fn resolve_many<'a>(
        &'a self,
        keys: &'a [&'a str],
    ) -> StoreFuture<'a, Vec<Option<ChunkLocation>>>;
}

impl<R: ChunkResolver> ErasedChunkResolver for R {
    fn resolve<'a>(&'a self, key: &'a str) -> StoreFuture<'a, Option<ChunkLocation>> {
        Box::pin(ChunkResolver::resolve(self, key))
    }

    fn resolve_many<'a>(
        &'a self,
        keys: &'a [&'a str],
    ) -> StoreFuture<'a, Vec<Option<ChunkLocation>>> {
        Box::pin(ChunkResolver::resolve_many(self, keys))
    }
}

/// Type-erased, cheaply cloneable [`ChunkResolver`] for dynamic dispatch.
#[derive(Clone)]
pub struct DynChunkResolver(Arc<dyn ErasedChunkResolver>);

impl DynChunkResolver {
    /// Erase the concrete type of `resolver`.
    pub fn new<R: ChunkResolver + 'static>(resolver: R) -> Self {
        Self(Arc::new(resolver))
    }
}

impl fmt::Debug for DynChunkResolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynChunkResolver").finish_non_exhaustive()
    }
}

impl ChunkResolver for DynChunkResolver {
    fn resolve<'a>(
        &'a self,
        key: &'a str,
    ) -> impl Future<Output = Result<Option<ChunkLocation>, Error>> + MaybeSend {
        self.0.resolve(key)
    }

    fn resolve_many<'a>(
        &'a self,
        keys: &'a [&'a str],
    ) -> impl Future<Output = Result<Vec<Option<ChunkLocation>>, Error>> + MaybeSend {
        self.0.resolve_many(keys)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn byte_range_into_std_range_and_store_read() {
        let r = ByteRange::from_offset_len(10, 5).unwrap();
        assert_eq!(Range::<u64>::from(r), 10..15);
        let back: Range<u64> = r.into();
        assert_eq!(ByteRange::try_from(back).unwrap(), r);

        let mem = crate::MemoryStore::from([("k", "v")]);
        futures_executor::block_on(async {
            assert_eq!(mem.read("k").await.unwrap().unwrap(), Bytes::from("v"));
            assert_eq!(mem.read("nope").await.unwrap(), None);
        });
    }

    use super::*;

    #[test]
    fn byte_range_rejects_overflow_and_reversal() {
        assert!(ByteRange::new(u64::MAX - 1, 1).is_ok());
        assert_eq!(
            ByteRange::new(u64::MAX, 1).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            ByteRange::from_bounds(5, 4).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        let r = ByteRange::from_bounds(4, 9).unwrap();
        assert_eq!(
            (r.offset(), r.len(), r.end(), r.is_empty()),
            (4, 5, 9, false)
        );
        assert_eq!(ByteRange::from_offset_len(4, 5).unwrap(), r);
        assert_eq!(ByteRange::try_from(4..9).unwrap(), r);
        assert_eq!(r.to_string(), "4..9");
        assert_eq!(GetRange::from(r), GetRange::Bounded(r));
        assert_eq!(
            GetOptions::default()
                .with_bounded_range(4, 5)
                .unwrap()
                .range,
            Some(GetRange::Bounded(r))
        );
        assert_eq!(
            GetOptions::default()
                .with_bounded_range(u64::MAX, 1)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }

    #[cfg(target_arch = "wasm32")]
    #[test]
    fn non_send_store_compiles_on_wasm32() {
        use std::cell::RefCell;
        use std::rc::Rc;

        struct LocalWasmStore(Rc<RefCell<u32>>);

        impl Store for LocalWasmStore {
            fn get<'a>(
                &'a self,
                _key: &'a str,
                _opts: GetOptions<'a>,
            ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
                let rc = Rc::clone(&self.0);
                async move {
                    *rc.borrow_mut() += 1;
                    Ok(None)
                }
            }

            fn origin(&self) -> Origin {
                Origin::Remote
            }
        }

        let s = LocalWasmStore(Rc::new(RefCell::new(0)));
        let _d = DynStore::new(s);
    }
}
