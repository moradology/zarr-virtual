//! Shared test helpers: a recording backend and terse read wrappers.

use std::future::Future;
use std::sync::Mutex;

use bytes::Bytes;

use crate::error::Error;
use crate::memory::MemoryStore;
use crate::policy::AuthorizedUri;
use crate::store::{ByteRange, GetOptions, GetRange, GetResult, MaybeSend, Origin, Store};

/// Drive a future to completion.
pub(crate) fn run<F: std::future::Future>(fut: F) -> F::Output {
    futures_executor::block_on(fut)
}

/// One backend call observed by [`RecordingStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Call {
    /// `get(key, opts)` with the requested range.
    Get(String, Option<GetRange>),
    /// `get_ranges(key, ranges)`.
    Ranges(String, Vec<ByteRange>),
    /// `get_external(uri, opts)` with the requested range.
    External(String, Option<GetRange>),
    /// `get_external_ranges(uri, ranges)`.
    ExternalRanges(String, Vec<ByteRange>),
    /// `list_dir(prefix)`.
    List(String),
}

impl Call {
    /// The key or URI the call targeted.
    pub(crate) fn target(&self) -> &str {
        match self {
            Self::Get(k, _)
            | Self::Ranges(k, _)
            | Self::External(k, _)
            | Self::ExternalRanges(k, _)
            | Self::List(k) => k,
        }
    }
}

/// A [`MemoryStore`] that records every backend call and reports a configurable [`Origin`].
///
/// `get_ranges` and `get_external_ranges` are served in one recorded call each (like a
/// coalescing transport), so tests can count batches.
#[derive(Debug)]
pub(crate) struct RecordingStore {
    pub(crate) mem: MemoryStore,
    origin: Origin,
    calls: Mutex<Vec<Call>>,
}

impl RecordingStore {
    pub(crate) fn new(mem: MemoryStore, origin: Origin) -> Self {
        Self {
            mem,
            origin,
            calls: Mutex::new(Vec::new()),
        }
    }

    /// Calls recorded since the last `take_calls`, clearing the log.
    pub(crate) fn take_calls(&self) -> Vec<Call> {
        std::mem::take(&mut *self.calls.lock().unwrap())
    }

    /// Number of calls recorded so far (without clearing).
    pub(crate) fn call_count(&self) -> usize {
        self.calls.lock().unwrap().len()
    }

    fn record(&self, call: Call) {
        self.calls.lock().unwrap().push(call);
    }
}

impl Store for RecordingStore {
    fn get<'a>(
        &'a self,
        key: &'a str,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        self.record(Call::Get(key.to_string(), opts.range));
        self.mem.get(key, opts)
    }

    fn origin(&self) -> Origin {
        self.origin
    }

    fn get_ranges<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [ByteRange],
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<Vec<Bytes>>, Error>> + MaybeSend {
        self.record(Call::Ranges(key.to_string(), ranges.to_vec()));
        async move {
            let mut out = Vec::with_capacity(ranges.len());
            for r in ranges {
                let o = opts.with_range(GetRange::Bounded(*r));
                match self.mem.get(key, o).await? {
                    Some(res) => out.push(res.bytes),
                    None => return Ok(None),
                }
            }
            Ok(Some(out))
        }
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> impl Future<Output = Result<Option<Vec<String>>, Error>> + MaybeSend {
        self.record(Call::List(prefix.to_string()));
        self.mem.list_dir(prefix)
    }

    fn get_external<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        self.record(Call::External(uri.as_str().to_string(), opts.range));
        self.mem.get_external(uri, opts)
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        ranges: &'a [ByteRange],
    ) -> impl Future<Output = Result<Option<Vec<Bytes>>, Error>> + MaybeSend {
        self.record(Call::ExternalRanges(
            uri.as_str().to_string(),
            ranges.to_vec(),
        ));
        async move {
            let mut out = Vec::with_capacity(ranges.len());
            for r in ranges {
                let o = GetOptions::default().with_range(GetRange::Bounded(*r));
                match self.mem.get_external(uri, o).await? {
                    Some(res) => out.push(res.bytes),
                    None => return Ok(None),
                }
            }
            Ok(Some(out))
        }
    }
}

/// `store.get(key)` as owned bytes.
pub(crate) fn get(store: &(impl Store + ?Sized), key: &str) -> Result<Option<Vec<u8>>, Error> {
    run(store.get(key, GetOptions::default())).map(|r| r.map(|r| r.bytes.to_vec()))
}

/// `store.get(key, Bounded(start..end))` as owned bytes.
pub(crate) fn get_range(
    store: &(impl Store + ?Sized),
    key: &str,
    start: u64,
    end: u64,
) -> Result<Option<Vec<u8>>, Error> {
    let opts =
        GetOptions::default().with_range(GetRange::Bounded(ByteRange::from_bounds(start, end)?));
    run(store.get(key, opts)).map(|r| r.map(|r| r.bytes.to_vec()))
}

/// Object size via a zero-length suffix probe.
pub(crate) fn size(store: &(impl Store + ?Sized), key: &str) -> Result<Option<u64>, Error> {
    let opts = GetOptions::default().with_range(GetRange::Suffix(0));
    run(store.get(key, opts)).map(|r| r.and_then(|r| r.total_size))
}

/// `store.get_many(keys)` as owned bytes.
pub(crate) fn get_many(
    store: &(impl Store + ?Sized),
    keys: &[&str],
) -> Result<Vec<Option<Vec<u8>>>, Error> {
    run(store.get_many(keys, 4)).map(|v| v.into_iter().map(|b| b.map(|b| b.to_vec())).collect())
}

/// `ByteRange::new(offset, len)`, unwrapped.
pub(crate) fn br(offset: u64, len: u64) -> ByteRange {
    ByteRange::new(offset, len).unwrap()
}

/// Start with the exact little-endian bytes from #89, then sweep adjacent
/// representable values across the exponent range, including both signs.
#[cfg(any(feature = "icechunk", feature = "kerchunk"))]
pub(crate) fn float64_fills() -> impl Iterator<Item = f64> {
    let reported = f64::from_bits(0xbfed_16b9_4464_ddc3);
    assert_eq!(reported, -0.9090238891430363);
    [
        reported,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1e-150,
        1.0,
        1e150,
        f64::MAX,
    ]
    .into_iter()
    .flat_map(|x| [x, x.next_down(), x.next_up()])
    .filter(|x| x.is_finite())
    .flat_map(|x| [x, -x])
}

#[cfg(any(feature = "icechunk", feature = "kerchunk"))]
pub(crate) fn assert_fill_bits(meta: &crate::ArrayMeta, expected: f64) {
    let actual = meta.fill_value.as_ref().unwrap().as_f64().unwrap();
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{expected:?} became {actual:?}"
    );
}
