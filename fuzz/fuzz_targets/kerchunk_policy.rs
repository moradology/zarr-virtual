//! `kerchunk_policy(manifest, origin, config, operation)`
//!
//! Parses a structured (or raw) Kerchunk v1 manifest under a fuzzed origin, [`EndpointPolicy`]
//! and [`ReadLimits`], then runs fuzzed read operations against a recording mock [`Store`] with
//! **zero network access**.
//!
//! Invariants:
//! - Every backend read is an external read (`get_external`) of a URI that the store's endpoint
//!   policy authorizes for the store's origin (`store.policy().authorize(store.origin(), uri)`);
//!   the backing key space is never read directly.
//! - Operations refused with [`ErrorKind::Forbidden`] perform zero backend reads. `get_many`
//!   authorizes (and cap-checks) every key before its first read, so a batch containing any
//!   forbidden key fails with zero backend reads.
//! - Every successful read returns at most `max_chunk_bytes` (lowered further by
//!   `GetOptions::max_bytes`), inline or external.
//! - Single `get`, batched `get_many`, `GetRange::Bounded` / `GetRange::Suffix` reads and
//!   `get_ranges` agree.
//! - A remote manifest URI or a remote backend makes the store `Origin::Remote`.
#![no_main]

use std::cell::Cell;
use std::future::{self, Future};
use std::sync::Mutex;

use arbitrary::Arbitrary;
use futures_executor::block_on;
use libfuzzer_sys::fuzz_target;
use zarr_virtual::{
    AuthorizedUri, ByteRange, Bytes, EndpointPolicy, Error, ErrorKind, GetOptions, GetRange,
    GetResult, KerchunkStore, LocalTargets, MaybeSend, Origin, ReadLimits, RemoteTargets, Store,
    UrlPrefix,
};

const URIS: &[&str] = &[
    "https://cdn.example/data/a.bin",
    "https://cdn.example/data/big.bin",
    "https://cdn.example/data/missing.bin",
    "s3://bucket/a.bin",
    "s3://bucket-other/a.bin",
    "/etc/passwd",
    "/srv/data/a.bin",
    "file:///etc/passwd",
    "file:///srv/data/a.bin",
    "data/a.bin",
    "../data/a.bin",
    "../../secret",
    "./a.bin",
    "a.bin?sig=1#frag",
    "//cdn.example/data/a.bin",
    "http://127.0.0.1/a",
    "http://2130706433/a",
    "http://169.254.169.254/latest/meta-data",
    "http://[::ffff:10.0.0.1]/a",
    "http://localhost:8080/a",
    "https://cdn.example/data/%2e%2e/x",
    "https://cdn.example/data/%252e%252e/x",
    "ftp://x/a",
    "/vsis3/bucket/a.bin",
    "/vsicurl/http://127.0.0.1/a",
    "HTTPS://CDN.EXAMPLE/data/a.bin",
    "https://cdn.example/data/a.bin\n",
];

const ORIGINS: &[&str] = &[
    "https://cdn.example/refs/m.json",
    "https://cdn.example/refs/m.json?sig=abc",
    "s3://bucket/refs/m.json",
    "/srv/refs/m.json",
    "file:///srv/refs/m.json",
    "refs/m.json",
    "m.json",
    "",
];

/// Allowlist prefixes and local roots. `""` (and other invalid prefixes) are rejected by
/// `UrlPrefix::new` and skipped.
const PREFIXES: &[&str] = &[
    "https://cdn.example/",
    "https://cdn.example/data",
    "s3://bucket",
    "/srv/",
    "/srv/data",
    "http://127.0.0.1/",
    "",
];

const CAPS: &[usize] = &[0, 1, 7, 64, 4096, 1 << 20, usize::MAX];

fn pick<'a>(table: &[&'a str], i: u8) -> &'a str {
    table[usize::from(i) % table.len()]
}

fn cap_at(i: u8) -> usize {
    CAPS[usize::from(i) % CAPS.len()]
}

#[derive(Arbitrary, Debug)]
enum Text {
    Known(u8),
    Raw(String),
}

impl Text {
    fn resolve(&self, table: &[&str]) -> String {
        match self {
            Self::Known(i) => pick(table, *i).to_string(),
            Self::Raw(s) => s.clone(),
        }
    }
}

#[derive(Arbitrary, Debug)]
enum UriSpec {
    Plain(Text),
    /// `{{name}}` + suffix, optionally repeated.
    Templated {
        name: u8,
        suffix: String,
        repeat: u8,
    },
}

#[derive(Arbitrary, Debug)]
enum RefSpec {
    Inline(String),
    Base64(Vec<u8>),
    BadBase64(String),
    Whole(UriSpec),
    Range {
        uri: UriSpec,
        offset: u16,
        length: u16,
    },
    HugeRange {
        uri: UriSpec,
        offset: u64,
        length: u64,
    },
    Malformed(u8),
}

#[derive(Arbitrary, Debug)]
struct ConfigSpec {
    max_chunk_bytes: u8,
    max_target_uri: u8,
    max_expanded: u8,
    max_manifest: u8,
    /// `Some`: `RemoteTargets::Prefixes` (invalid prefixes skipped).
    allowlist: Option<Vec<Text>>,
    /// Bit 0 (the old `deny_private` flag): without an allowlist, `PublicOnly` when set and
    /// `Unrestricted` when clear. Bit 1: without `local_roots`, `LocalTargets::AnyPath` when set
    /// and `LocalTargets::Forbidden` when clear.
    modes: u8,
    /// `Some`: `LocalTargets::Under(roots)`.
    local_roots: Option<Vec<Text>>,
}

#[derive(Arbitrary, Debug)]
enum Op {
    Get(u8),
    /// `GetRange::Bounded(start..end)`.
    Range(u8, u16, u16),
    /// `get_many(keys)`; the flag selects concurrency 4 (set) or 1.
    Batch(Vec<u8>, bool),
    /// `get_ranges(key, [(offset, len)])`.
    Ranges(u8, Vec<(u16, u16)>),
    /// `GetRange::Suffix(0)` size probe.
    Size(u8),
    /// `GetRange::Suffix(n)`.
    Suffix(u8, u16),
    /// `get` with `GetOptions::max_bytes` from `CAPS`.
    GetMax(u8, u8),
}

#[derive(Arbitrary, Debug)]
enum Manifest {
    Structured {
        templates: Vec<(u8, Text)>,
        refs: Vec<(String, RefSpec)>,
        with_metadata: bool,
    },
    Raw(Vec<u8>),
}

#[derive(Arbitrary, Debug)]
struct Input {
    manifest: Manifest,
    origin: Text,
    backend_remote: bool,
    config: ConfigSpec,
    ops: Vec<Op>,
}

const TEMPLATE_NAMES: &[&str] = &["cdn", "b", "loc", "rel", "x"];

fn template_name(i: u8) -> &'static str {
    TEMPLATE_NAMES[usize::from(i) % TEMPLATE_NAMES.len()]
}

fn uri_json(spec: &UriSpec) -> String {
    match spec {
        UriSpec::Plain(t) => t.resolve(URIS),
        UriSpec::Templated {
            name,
            suffix,
            repeat,
        } => {
            let piece = format!("{{{{{}}}}}", template_name(*name));
            format!("{}{suffix}", piece.repeat(usize::from(*repeat % 8) + 1))
        }
    }
}

fn ref_json(spec: &RefSpec) -> serde_json::Value {
    use serde_json::json;
    match spec {
        RefSpec::Inline(s) => json!(s),
        RefSpec::Base64(b) => json!(format!("base64:{}", b64(b))),
        RefSpec::BadBase64(s) => json!(format!("base64:{s}")),
        RefSpec::Whole(u) => json!([uri_json(u)]),
        RefSpec::Range {
            uri,
            offset,
            length,
        } => json!([uri_json(uri), offset, length]),
        RefSpec::HugeRange {
            uri,
            offset,
            length,
        } => json!([uri_json(uri), offset, length]),
        RefSpec::Malformed(k) => match k % 4 {
            0 => json!([]),
            1 => json!([1, 2, 3]),
            2 => json!(["a", -1, 2]),
            _ => json!(null),
        },
    }
}

fn b64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            if i <= c.len() {
                out.push(T[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Deterministic, network-free object content: every target exists except `*missing*`; `*big*`
/// objects are larger than the small caps.
fn content(key: &str) -> Option<Vec<u8>> {
    if key.contains("missing") {
        return None;
    }
    let h = key.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |s, b| {
        (s ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    let len = if key.contains("big") {
        10_000
    } else {
        (h % 200) as usize + 1
    };
    Some((0..len).map(|i| (i as u8) ^ (h as u8)).collect())
}

/// Serve `opts` from `all` like a well-behaved backend: exact bounded ranges (out of bounds is
/// `InvalidInput`), suffixes with `total_size`, and `max_bytes` refused with `LimitExceeded`.
fn serve(
    key: &str,
    all: Option<Vec<u8>>,
    opts: &GetOptions<'_>,
) -> Result<Option<GetResult>, Error> {
    let Some(all) = all else {
        return Ok(None);
    };
    let total = all.len() as u64;
    let (start, end) = match opts.range {
        None => (0, total),
        Some(GetRange::Bounded(r)) if r.end() > total => {
            return Err(Error::new(ErrorKind::InvalidInput, "range out of bounds").with_key(key));
        }
        Some(GetRange::Bounded(r)) => (r.start(), r.end()),
        Some(GetRange::Suffix(n)) => (total - n.min(total), total),
    };
    if opts.max_bytes.is_some_and(|max| end - start > max) {
        return Err(Error::new(ErrorKind::LimitExceeded, "response too large").with_key(key));
    }
    let bytes = Bytes::copy_from_slice(&all[start as usize..end as usize]);
    Ok(Some(GetResult::new(bytes).with_total_size(total)))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Call {
    Get(String),
    External(String),
}

#[derive(Debug)]
struct RecordingStore {
    origin: Origin,
    reads: Mutex<Vec<Call>>,
}

impl RecordingStore {
    fn take_reads(&self) -> Vec<Call> {
        std::mem::take(&mut *self.reads.lock().unwrap())
    }
}

impl Store for RecordingStore {
    fn get<'a>(
        &'a self,
        key: &'a str,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        self.reads.lock().unwrap().push(Call::Get(key.to_string()));
        future::ready(serve(key, content(key), &opts))
    }

    fn origin(&self) -> Origin {
        self.origin
    }

    fn get_external<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        let uri = uri.as_str();
        self.reads
            .lock()
            .unwrap()
            .push(Call::External(uri.to_string()));
        future::ready(serve(uri, content(uri), &opts))
    }
}

fn build_limits(c: &ConfigSpec) -> ReadLimits {
    ReadLimits::default()
        .with_max_chunk_bytes(cap_at(c.max_chunk_bytes))
        .with_max_kerchunk_target_uri_bytes(cap_at(c.max_target_uri))
        .with_max_kerchunk_expanded_bytes(cap_at(c.max_expanded))
        .with_max_kerchunk_manifest_bytes(cap_at(c.max_manifest).max(1 << 16))
}

fn build_policy(c: &ConfigSpec) -> EndpointPolicy {
    let remote = match &c.allowlist {
        Some(list) => RemoteTargets::Prefixes(
            list.iter()
                .filter_map(|t| UrlPrefix::new(t.resolve(PREFIXES)).ok())
                .collect(),
        ),
        None if c.modes & 1 == 1 => RemoteTargets::PublicOnly,
        None => RemoteTargets::Unrestricted,
    };
    let local = match &c.local_roots {
        Some(roots) => LocalTargets::Under(roots.iter().map(|t| t.resolve(PREFIXES)).collect()),
        None if c.modes & 2 == 2 => LocalTargets::AnyPath,
        None => LocalTargets::Forbidden,
    };
    EndpointPolicy::default()
        .remote_targets(remote)
        .local_targets(local)
}

type Kerchunk = KerchunkStore<RecordingStore>;
type Read = Result<Option<Bytes>, Error>;

fn kind<T>(r: &Result<T, Error>) -> Option<ErrorKind> {
    r.as_ref().err().map(Error::kind)
}

/// Whether two failures of the same request agree. Refusals made before any backend read
/// (`Forbidden`, `LimitExceeded`, out-of-bounds `InvalidInput`) are checked in a different order by
/// `get` and `get_ranges`, so a request that trips several may report any of them; callers also
/// check that such a refusal performed zero reads.
fn same_failure(a: ErrorKind, b: ErrorKind) -> bool {
    use ErrorKind::{Forbidden, InvalidInput, LimitExceeded};
    let pre_read = |k| matches!(k, Forbidden | InvalidInput | LimitExceeded);
    a == b || (pre_read(a) && pre_read(b))
}

fn check_cap(bytes: &[u8], cap: usize) {
    assert!(
        bytes.len() <= cap,
        "read {} bytes over cap {cap}",
        bytes.len()
    );
}

struct Harness {
    store: Kerchunk,
    /// Backend reads made by the most recent store call.
    last_reads: Cell<usize>,
    cap: usize,
    keys: Vec<String>,
}

impl Harness {
    /// Run one store call, then check every backend read it made: only authorized external
    /// reads, and none at all when the call was refused as `Forbidden`. Returns the result and
    /// the number of backend reads.
    fn call<T, F: Future<Output = Result<T, Error>>>(&self, fut: F) -> (Result<T, Error>, usize) {
        let res = block_on(fut);
        let reads = self.store.inner().take_reads();
        let policy = self.store.policy();
        let origin = self.store.origin();
        for read in &reads {
            match read {
                Call::External(uri) => assert!(
                    policy.authorize(origin, uri).is_ok(),
                    "backend read an unauthorized target {uri:?} (origin {origin:?}, {policy:?})"
                ),
                Call::Get(key) => panic!("Kerchunk read backing key {key:?} directly"),
            }
        }
        if kind(&res) == Some(ErrorKind::Forbidden) {
            assert!(reads.is_empty(), "denied operation read {reads:?}");
        }
        self.last_reads.set(reads.len());
        (res, reads.len())
    }

    fn get(&self, key: &str, opts: GetOptions<'_>) -> Result<Option<GetResult>, Error> {
        let res = self.call(self.store.get(key, opts)).0;
        if let Ok(Some(r)) = &res {
            check_cap(&r.bytes, self.cap);
            if let Some(max) = opts.max_bytes {
                assert!(r.bytes.len() as u64 <= max, "read over max_bytes {max}");
            }
        }
        res
    }

    fn read(&self, key: &str, range: Option<GetRange>) -> Read {
        let mut opts = GetOptions::default();
        opts.range = range;
        self.get(key, opts).map(|r| r.map(|r| r.bytes))
    }

    fn bounded(&self, key: &str, r: ByteRange) -> Read {
        self.read(key, Some(GetRange::Bounded(r)))
    }

    fn get_many(
        &self,
        keys: &[&str],
        concurrency: usize,
    ) -> (Result<Vec<Option<Bytes>>, Error>, usize) {
        let (res, reads) = self.call(self.store.get_many(keys, concurrency));
        if let Ok(out) = &res {
            assert_eq!(out.len(), keys.len());
            out.iter().flatten().for_each(|b| check_cap(b, self.cap));
        }
        (res, reads)
    }

    fn get_ranges(&self, key: &str, ranges: &[ByteRange]) -> Result<Option<Vec<Bytes>>, Error> {
        let res = self
            .call(self.store.get_ranges(key, ranges, GetOptions::default()))
            .0;
        if let Ok(Some(out)) = &res {
            assert_eq!(out.len(), ranges.len());
            for (b, r) in out.iter().zip(ranges) {
                check_cap(b, self.cap);
                assert_eq!(
                    b.len() as u64,
                    r.len(),
                    "get_ranges of {key:?} returned a short range"
                );
            }
        }
        res
    }

    fn key_at(&self, i: u8) -> String {
        self.keys[usize::from(i) % self.keys.len()].clone()
    }

    fn op(&self, op: &Op) {
        match op {
            Op::Get(i) => {
                let key = self.key_at(*i);
                let res = self.read(&key, None);
                // A single-key batch agrees with `get`, failure kind included.
                let (batch, _) = self.get_many(&[key.as_str()], 2);
                match (&res, &batch) {
                    (Ok(single), Ok(out)) => assert_eq!(
                        single.as_ref(),
                        out[0].as_ref(),
                        "batch read of {key:?} disagrees with get"
                    ),
                    (Err(a), Err(b)) => assert_eq!(
                        a.kind(),
                        b.kind(),
                        "get and get_many of {key:?} fail differently: {a:?} vs {b:?}"
                    ),
                    _ => panic!("get({key:?}) = {res:?} but get_many = {batch:?}"),
                }
                if let Ok(Some(b)) = &res {
                    self.check_agreement(&key, b);
                }
            }
            Op::Range(i, s, e) => {
                let key = self.key_at(*i);
                let Ok(r) = ByteRange::from_bounds(u64::from(*s), u64::from(*e)) else {
                    return;
                };
                let res = self.bounded(&key, r);
                let res_reads = self.last_reads.get();
                if let Ok(Some(b)) = &res {
                    assert_eq!(b.len() as u64, r.len(), "short bounded read of {key:?}");
                }
                let list = self.get_ranges(&key, &[r]);
                let list_reads = self.last_reads.get();
                if kind(&res) == Some(ErrorKind::Forbidden)
                    || kind(&list) == Some(ErrorKind::Forbidden)
                {
                    assert!(
                        res.is_err() && list.is_err() && res_reads == 0 && list_reads == 0,
                        "forbidden range of {key:?} was read: {res:?} / {list:?}"
                    );
                }
                match (&res, &list) {
                    (Ok(a), Ok(b)) => assert_eq!(
                        a.as_ref(),
                        b.as_ref().map(|v| &v[0]),
                        "bounded read and get_ranges of {key:?} disagree"
                    ),
                    (Err(a), Err(b)) => assert!(
                        same_failure(a.kind(), b.kind()),
                        "bounded read and get_ranges of {key:?} fail differently: {a:?} vs {b:?}"
                    ),
                    _ => panic!("bounded read of {key:?} = {res:?} but get_ranges = {list:?}"),
                }
                if let (Ok(Some(part)), Ok(Some(whole))) = (&res, self.read(&key, None))
                    && r.end() <= whole.len() as u64
                {
                    assert_eq!(part[..], whole[r.start() as usize..r.end() as usize]);
                }
            }
            Op::Batch(idx, wide) => {
                let ks: Vec<String> = idx.iter().take(16).map(|&i| self.key_at(i)).collect();
                let krefs: Vec<&str> = ks.iter().map(String::as_str).collect();
                let (res, batch_reads) = self.get_many(&krefs, if *wide { 4 } else { 1 });
                let singles: Vec<Read> = ks.iter().map(|k| self.read(k, None)).collect();
                if singles
                    .iter()
                    .any(|s| kind(s) == Some(ErrorKind::Forbidden))
                {
                    // Every authorization happens before the first backend read.
                    assert!(res.is_err(), "batch with a forbidden key succeeded");
                    assert_eq!(
                        batch_reads, 0,
                        "batch with a forbidden key read the backend"
                    );
                }
                match &res {
                    Ok(out) => {
                        for ((k, s), b) in ks.iter().zip(&singles).zip(out) {
                            assert_eq!(
                                s.as_ref().ok(),
                                Some(b),
                                "get_many disagrees with get({k:?}) = {s:?}"
                            );
                        }
                    }
                    Err(e) => assert!(
                        singles.iter().any(Result::is_err),
                        "get_many failed ({e:?}) but every single get succeeded"
                    ),
                }
            }
            Op::Ranges(i, rs) => {
                let key = self.key_at(*i);
                let rs: Vec<ByteRange> = rs
                    .iter()
                    .take(8)
                    .map(|&(o, l)| ByteRange::from_offset_len(u64::from(o), u64::from(l)).unwrap())
                    .collect();
                let res = self.get_ranges(&key, &rs);
                let singles: Vec<Read> = rs.iter().map(|&r| self.bounded(&key, r)).collect();
                match &res {
                    Ok(Some(out)) => {
                        for ((r, s), b) in rs.iter().zip(&singles).zip(out) {
                            assert_eq!(
                                s.as_ref().ok().and_then(Option::as_ref),
                                Some(b),
                                "get_ranges disagrees with bounded read {r:?} of {key:?}"
                            );
                        }
                    }
                    Ok(None) => assert!(
                        singles.iter().all(|s| matches!(s, Ok(None))),
                        "get_ranges of {key:?} is a hole but a bounded read is not: {singles:?}"
                    ),
                    Err(e) => assert!(
                        rs.is_empty() || singles.iter().any(Result::is_err),
                        "get_ranges of {key:?} failed ({e:?}) but every bounded read succeeded"
                    ),
                }
            }
            Op::Size(i) => {
                let key = self.key_at(*i);
                let res = self.get(&key, GetOptions::default().with_range(GetRange::Suffix(0)));
                if let Ok(Some(r)) = &res {
                    assert!(r.bytes.is_empty(), "size probe returned bytes");
                    if let Ok(Some(whole)) = self.read(&key, None) {
                        assert_eq!(r.total_size, Some(whole.len() as u64), "size of {key:?}");
                    }
                }
            }
            Op::Suffix(i, n) => {
                let key = self.key_at(*i);
                let n = u64::from(*n);
                let res = self.get(&key, GetOptions::default().with_range(GetRange::Suffix(n)));
                if let Ok(Some(r)) = &res {
                    let total = r.total_size.expect("suffix read without total_size");
                    let len = r.bytes.len() as u64;
                    assert_eq!(len, n.min(total), "suffix length of {key:?}");
                    let tail = ByteRange::from_bounds(total - len, total).unwrap();
                    assert_eq!(
                        self.bounded(&key, tail).ok().flatten().as_ref(),
                        Some(&r.bytes),
                        "suffix of {key:?} disagrees with the bounded tail read"
                    );
                }
            }
            Op::GetMax(i, m) => {
                let key = self.key_at(*i);
                let max = u64::try_from(cap_at(*m)).unwrap_or(u64::MAX);
                let res = self
                    .get(&key, GetOptions::default().with_max_bytes(max))
                    .map(|r| r.map(|r| r.bytes));
                match self.read(&key, None) {
                    Ok(Some(whole)) if whole.len() as u64 <= max => assert_eq!(
                        res.as_ref().ok(),
                        Some(&Some(whole)),
                        "max_bytes {max} changed a read that fits"
                    ),
                    Ok(Some(_)) => assert_eq!(
                        kind(&res),
                        Some(ErrorKind::LimitExceeded),
                        "max_bytes {max} not enforced for {key:?}"
                    ),
                    Ok(None) => assert!(matches!(res, Ok(None)), "hole {key:?} became {res:?}"),
                    Err(e) => assert!(
                        res.is_err(),
                        "get({key:?}) failed ({e:?}) but max read did not"
                    ),
                }
            }
        }
    }

    /// A successful single `get` must agree with batch, full-range, range-list, suffix and
    /// `max_bytes` reads.
    fn check_agreement(&self, key: &str, bytes: &Bytes) {
        let n = bytes.len() as u64;
        let full = ByteRange::from_offset_len(0, n).unwrap();
        assert_eq!(
            self.bounded(key, full).ok().flatten().as_ref(),
            Some(bytes),
            "bounded 0..{n} read of {key:?}"
        );
        let ranges = self.get_ranges(key, &[full]).expect("range list after get");
        assert_eq!(
            ranges.as_ref().map(|v| &v[0]),
            Some(bytes),
            "get_ranges of {key:?}"
        );
        if n > 2 {
            let mid = self
                .bounded(key, ByteRange::from_bounds(1, n - 1).unwrap())
                .expect("sub-range read");
            assert_eq!(mid.as_deref(), Some(&bytes[1..bytes.len() - 1]));
            let tail = self
                .read(key, Some(GetRange::Suffix(n - 1)))
                .expect("suffix read");
            assert_eq!(tail.as_deref(), Some(&bytes[1..]));
        }
        let exact = self
            .get(key, GetOptions::default().with_max_bytes(n))
            .expect("read with max_bytes = len");
        assert_eq!(exact.map(|r| r.bytes).as_ref(), Some(bytes));
        if n > 0 {
            let over = self.get(key, GetOptions::default().with_max_bytes(n - 1));
            assert_eq!(
                kind(&over),
                Some(ErrorKind::LimitExceeded),
                "max_bytes below the payload size not enforced for {key:?}: {over:?}"
            );
        }
    }
}

fn run(input: Input) {
    let (bytes, mut keys) = match &input.manifest {
        Manifest::Raw(raw) => (raw.clone(), Vec::new()),
        Manifest::Structured {
            templates,
            refs,
            with_metadata,
        } => {
            let mut tmpl = serde_json::Map::new();
            tmpl.insert("cdn".into(), "https://cdn.example/data".into());
            tmpl.insert("b".into(), "s3://bucket".into());
            tmpl.insert("loc".into(), "/srv/data".into());
            tmpl.insert("rel".into(), "..".into());
            for (n, v) in templates {
                tmpl.insert(template_name(*n).into(), v.resolve(URIS).into());
            }
            let mut r = serde_json::Map::new();
            if *with_metadata {
                r.insert(".zgroup".into(), r#"{"zarr_format":2}"#.into());
            }
            let mut keys = Vec::new();
            for (k, spec) in refs.iter().take(64) {
                r.insert(k.clone(), ref_json(spec));
                keys.push(k.trim_start_matches('/').to_string());
            }
            let doc = serde_json::json!({ "version": 1, "templates": tmpl, "refs": r });
            (serde_json::to_vec(&doc).unwrap(), keys)
        }
    };
    keys.extend(["a/0", ".zmetadata", "nope"].map(String::from));

    let origin = input.origin.resolve(ORIGINS);
    let limits = build_limits(&input.config);
    let policy = build_policy(&input.config);
    let cap = limits.max_chunk_bytes();
    let backend = RecordingStore {
        origin: if input.backend_remote {
            Origin::Remote
        } else {
            Origin::Local
        },
        reads: Mutex::new(Vec::new()),
    };
    let mut builder = KerchunkStore::builder(backend)
        .endpoints(policy.clone())
        .limits(limits.clone());
    if !origin.is_empty() {
        builder = builder.manifest_uri(origin.as_str());
    }
    let Ok(store) = builder.parse(&bytes) else {
        return;
    };
    // Parsing performs no I/O and keeps the configuration it was given.
    assert!(store.inner().take_reads().is_empty());
    assert_eq!(store.policy(), &policy);
    assert_eq!(store.limits(), &limits);
    // A remote backend or a remote manifest makes the whole store remote.
    if input.backend_remote || origin.starts_with("https://") || origin.starts_with("s3://") {
        assert_eq!(store.origin(), Origin::Remote, "origin {origin:?}");
    }

    let harness = Harness {
        store,
        last_reads: Cell::new(0),
        cap,
        keys,
    };
    for op in input.ops.iter().take(16) {
        harness.op(op);
    }
}

fuzz_target!(|input: Input| run(input));
