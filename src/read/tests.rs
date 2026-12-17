use super::*;
use crate::memory::MemoryStore;
use crate::policy::LocalTargets;
use crate::testutil::{Call, RecordingStore, br, get, get_many, get_range, run, size};
use std::collections::HashMap;
use std::future::{self, Future};

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------

/// A resolver backed by a fixed map; unknown keys are `Ok(None)`.
struct MapResolver(HashMap<String, ChunkLocation>);

impl ChunkResolver for MapResolver {
    fn resolve<'a>(
        &'a self,
        key: &'a str,
    ) -> impl Future<Output = Result<Option<ChunkLocation>, Error>> + MaybeSend {
        future::ready(Ok(self.0.get(key).cloned()))
    }
}

fn resolver<K: Into<String>>(entries: impl IntoIterator<Item = (K, ChunkLocation)>) -> MapResolver {
    MapResolver(entries.into_iter().map(|(k, v)| (k.into(), v)).collect())
}

fn inline(bytes: &[u8]) -> ChunkLocation {
    ChunkLocation::Inline(Bytes::copy_from_slice(bytes))
}

fn store_slice(key: &str, offset: u64, len: u64) -> ChunkLocation {
    ChunkLocation::Store {
        key: key.into(),
        range: Some(br(offset, len)),
    }
}

fn store_whole(key: &str) -> ChunkLocation {
    ChunkLocation::Store {
        key: key.into(),
        range: None,
    }
}

fn ext_slice(uri: &str, offset: u64, len: u64) -> ChunkLocation {
    ChunkLocation::External {
        uri: Arc::from(uri),
        range: Some(br(offset, len)),
    }
}

fn ext_whole(uri: &str) -> ChunkLocation {
    ChunkLocation::External {
        uri: Arc::from(uri),
        range: None,
    }
}

fn recording(entries: &[(&str, &[u8])], origin: Origin) -> RecordingStore {
    let mut mem = MemoryStore::new();
    for (k, v) in entries {
        mem.insert(*k, v.to_vec());
    }
    RecordingStore::new(mem, origin)
}

/// A `VirtualStore` with the default endpoint policy and limits.
fn vstore<S: Store>(
    inner: S,
    map: MapResolver,
    unresolved: Unresolved,
) -> VirtualStore<S, MapResolver> {
    VirtualStore::builder(inner, map)
        .unresolved(unresolved)
        .build()
}

fn with_range(range: GetRange) -> GetOptions<'static> {
    GetOptions::default().with_range(range)
}

fn bounded(start: u64, end: u64) -> GetOptions<'static> {
    with_range(GetRange::Bounded(
        ByteRange::from_bounds(start, end).unwrap(),
    ))
}

fn read(
    store: &(impl Store + ?Sized),
    key: &str,
    opts: GetOptions<'_>,
) -> Result<Option<GetResult>, Error> {
    run(store.get(key, opts))
}

fn read_ranges(
    store: &(impl Store + ?Sized),
    key: &str,
    ranges: &[ByteRange],
    opts: GetOptions<'_>,
) -> Result<Option<Vec<Vec<u8>>>, Error> {
    run(store.get_ranges(key, ranges, opts))
        .map(|v| v.map(|v| v.into_iter().map(|b| b.to_vec()).collect()))
}

fn kind_of<T: std::fmt::Debug>(res: Result<T, Error>) -> ErrorKind {
    res.unwrap_err().kind()
}

fn f32_bytes(vs: &[f32]) -> Vec<u8> {
    vs.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A recording backend that stamps `validator` on every store-key read and refuses a stale
/// `if_match` with `SourceChanged`. Every call is recorded,
/// including refused ones.
#[derive(Debug)]
struct ValidatedStore {
    rec: RecordingStore,
    validator: &'static str,
}

impl ValidatedStore {
    fn check(&self, key: &str, if_match: Option<&str>) -> Result<(), Error> {
        match if_match {
            Some(v) if v != self.validator => {
                Err(Error::new(ErrorKind::SourceChanged, "validator mismatch").with_key(key))
            }
            _ => Ok(()),
        }
    }
}

impl Store for ValidatedStore {
    fn get<'a>(
        &'a self,
        key: &'a str,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        let fut = self.rec.get(key, opts);
        async move {
            self.check(key, opts.if_match)?;
            Ok(fut.await?.map(|r| r.with_validator(self.validator)))
        }
    }

    fn origin(&self) -> Origin {
        self.rec.origin()
    }

    fn get_ranges<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [ByteRange],
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<Vec<Bytes>>, Error>> + MaybeSend {
        let fut = self.rec.get_ranges(key, ranges, opts);
        async move {
            self.check(key, opts.if_match)?;
            fut.await
        }
    }

    fn get_external<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        let fut = self.rec.get_external(uri, opts);
        async move {
            self.check(uri.as_str(), opts.if_match)?;
            Ok(fut.await?.map(|r| r.with_validator(self.validator)))
        }
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        ranges: &'a [ByteRange],
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<Vec<Bytes>>, Error>> + MaybeSend {
        let fut = self.rec.get_external_ranges(uri, ranges, opts);
        async move {
            self.check(uri.as_str(), opts.if_match)?;
            fut.await
        }
    }
}

/// A plain backend that ignores ranges and `max_bytes`, always returning 64 zero bytes.
#[derive(Debug)]
struct BigNativeStore;

impl Store for BigNativeStore {
    fn get<'a>(
        &'a self,
        _key: &'a str,
        _opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        future::ready(Ok(Some(GetResult::new(vec![0u8; 64]).with_total_size(64))))
    }

    fn origin(&self) -> Origin {
        Origin::Local
    }
}

// ---------------------------------------------------------------------------------------------
// SSRF blocking and coalesced external batches
// ---------------------------------------------------------------------------------------------

#[test]
fn get_many_coalesces_external_ranges_and_blocks_ssrf() {
    // A NetCDF4-like blob holding two chunks back-to-back, plus an inline chunk and a
    // whole-object chunk.
    let c0 = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let c1 = f32_bytes(&[10.0, 20.0, 30.0, 40.0]);
    let c2_inline = f32_bytes(&[5.0, 6.0, 7.0, 8.0]);
    let c3_whole = f32_bytes(&[50.0, 60.0, 70.0, 80.0]);
    let blob = [c0.clone(), c1.clone()].concat();

    let granule = "https://data.example/granule.nc";
    let whole = "https://data.example/chunk3.bin";
    let rec = recording(
        &[(granule, blob.as_slice()), (whole, c3_whole.as_slice())],
        Origin::Remote,
    );
    let store = vstore(
        rec,
        resolver([
            ("var/0.0", ext_slice(granule, 0, 16)),
            ("var/0.1", ext_slice(granule, 16, 16)),
            ("var/1.0", inline(&c2_inline)),
            ("var/1.1", ext_whole(whole)),
        ]),
        Unresolved::Missing,
    );

    let got = get_many(&store, &["var/0.0", "var/0.1", "var/1.0", "var/1.1"]).unwrap();
    assert_eq!(
        got,
        vec![Some(c0), Some(c1), Some(c2_inline), Some(c3_whole)]
    );
    // Both ranges into granule.nc collapse into one batched `get_external_ranges`; the whole
    // object is one `get_external`; the inline chunk costs nothing.
    let mut calls = store.inner().take_calls();
    calls.sort_by(|a, b| a.target().cmp(b.target()));
    assert_eq!(
        calls,
        vec![
            Call::External(whole.into(), None),
            Call::ExternalRanges(granule.into(), vec![br(0, 16), br(16, 16)]),
        ]
    );

    // A remote-origin manifest naming local files, traversals, unknown schemes or
    // private-network endpoints is refused before any backend read, on every path.
    for evil in [
        "file:///etc/passwd",
        "/etc/passwd",
        "../secret.nc",
        "ftp://bad/x",
        "http://169.254.169.254/latest/meta-data",
        "http://127.0.0.1:8080/admin",
        "http://localhost/x",
    ] {
        let rec = recording(&[(evil, &[0u8; 32][..])], Origin::Remote);
        let store = vstore(
            rec,
            resolver([
                ("var/0.0", ext_slice(evil, 0, 16)),
                ("var/0.1", ext_whole(evil)),
                ("ok/0", ext_slice(granule, 0, 16)),
                ("ok/1", store_slice("chunks/a", 0, 4)),
            ]),
            Unresolved::Missing,
        );
        for key in ["var/0.0", "var/0.1"] {
            let err = get_many(&store, &[key]).unwrap_err();
            assert_eq!(
                err.kind(),
                ErrorKind::Forbidden,
                "{evil} via get_many: {err:?}"
            );
            assert_eq!(
                kind_of(get(&store, key)),
                ErrorKind::Forbidden,
                "{evil} via get"
            );
            assert_eq!(
                kind_of(read_ranges(&store, key, &[br(0, 4)], GetOptions::default())),
                ErrorKind::Forbidden,
                "{evil} via get_ranges"
            );
            // Authorization of every target precedes the first backend read of a batch, even
            // when the refused key comes last.
            let err = get_many(&store, &["ok/0", "ok/1", key]).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::Forbidden, "{evil} in a mixed batch");
        }
        assert_eq!(
            store.inner().take_calls(),
            vec![],
            "{evil} reached the backend"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Missing targets vs holes
// ---------------------------------------------------------------------------------------------

#[test]
fn missing_virtual_targets_error_while_holes_and_missing_whole_store_objects_are_none() {
    let rec = recording(&[], Origin::Remote);
    let store = vstore(
        rec,
        resolver([
            (
                "var/0.0",
                ext_slice("https://data.example/missing_granule.nc", 0, 16),
            ),
            (
                "var/0.1",
                ext_whole("https://data.example/missing_whole.bin"),
            ),
            ("var/0.2", store_slice("chunks/gone", 4, 8)),
            ("var/0.3", store_whole("chunks/gone")),
        ]),
        Unresolved::Missing,
    );

    // The manifest vouched for these targets: a missing object is a broken reference
    // (`Backend`) naming the logical chunk key, on every read path, never a silent fill.
    for key in ["var/0.0", "var/0.1", "var/0.2"] {
        let err = get(&store, key).unwrap_err();
        assert_eq!(
            (err.kind(), err.key()),
            (ErrorKind::Backend, Some(key)),
            "get({key})"
        );
        let err = get_many(&store, &[key]).unwrap_err();
        assert_eq!(
            (err.kind(), err.key()),
            (ErrorKind::Backend, Some(key)),
            "get_many({key})"
        );
        let err = read_ranges(&store, key, &[br(0, 4)], GetOptions::default()).unwrap_err();
        assert_eq!(
            (err.kind(), err.key()),
            (ErrorKind::Backend, Some(key)),
            "get_ranges({key})"
        );
        assert_eq!(
            kind_of(read(&store, key, bounded(0, 4))),
            ErrorKind::Backend
        );
        // A batch containing holes alongside the broken reference still fails.
        assert_eq!(
            kind_of(get_many(&store, &["var/9.9", key, "var/0.3"])),
            ErrorKind::Backend
        );
    }

    // A whole-object store location whose object is missing is a hole.
    assert_eq!(get(&store, "var/0.3").unwrap(), None);
    assert_eq!(get_many(&store, &["var/0.3"]).unwrap(), vec![None]);
    assert_eq!(
        read_ranges(&store, "var/0.3", &[br(0, 4)], GetOptions::default()).unwrap(),
        None
    );

    // A key with no reference is genuinely absent: `None`, with zero backend reads.
    store.inner().take_calls();
    assert_eq!(get(&store, "var/1.1").unwrap(), None);
    assert_eq!(size(&store, "var/1.1").unwrap(), None);
    assert_eq!(
        get_many(&store, &["var/1.1", "var/1.2"]).unwrap(),
        vec![None, None]
    );
    assert_eq!(
        read_ranges(&store, "var/1.1", &[br(0, 4)], GetOptions::default()).unwrap(),
        None
    );
    assert_eq!(store.inner().take_calls(), vec![]);
}

#[cfg(feature = "kerchunk")]
#[test]
fn kerchunk_missing_local_targets_error_while_unlisted_keys_are_holes() {
    let manifest = serde_json::json!({
        "version": 1,
        "refs": {
            ".zgroup": r#"{"zarr_format":2}"#,
            "temp/.zarray": r#"{"zarr_format":2,"shape":[4,4],"chunks":[2,2],"dtype":"<f4","fill_value":"NaN","order":"C","compressor":null}"#,
            "temp/0.0": ["./does_not_exist.nc", 0, 16],
            "temp/0.1": ["./does_not_exist_whole.bin"]
        }
    });
    let kc = crate::KerchunkStore::builder(MemoryStore::new())
        .manifest_uri("/virtual/refs.json")
        .endpoints(EndpointPolicy::default().local_targets(LocalTargets::AnyPath))
        .parse(&serde_json::to_vec(&manifest).unwrap())
        .unwrap();

    for key in ["temp/0.0", "temp/0.1"] {
        let err = get_many(&kc, &[key]).unwrap_err();
        assert_eq!(
            (err.kind(), err.key()),
            (ErrorKind::Backend, Some(key)),
            "get_many({key})"
        );
        let err = get(&kc, key).unwrap_err();
        assert_eq!(
            (err.kind(), err.key()),
            (ErrorKind::Backend, Some(key)),
            "get({key})"
        );
    }

    // Unlisted keys are holes.
    assert_eq!(get(&kc, "temp/1.1").unwrap(), None);
    assert_eq!(get_many(&kc, &["temp/1.1"]).unwrap(), vec![None]);
}

// ---------------------------------------------------------------------------------------------
// Mid-object shards, decoys and validators
// ---------------------------------------------------------------------------------------------

/// A shard: two 8-byte inner chunks (with `gap` filler bytes between them) followed by a
/// 2-entry `(offset, nbytes)` u64-LE index.
fn build_shard(c0: [f32; 2], c1: [f32; 2], gap: usize) -> Vec<u8> {
    let b0 = f32_bytes(&c0);
    let b1 = f32_bytes(&c1);
    let mut buf = b0.clone();
    buf.resize(buf.len() + gap, 0xAA);
    let off1 = buf.len() as u64;
    buf.extend_from_slice(&b1);
    for (off, len) in [(0, b0.len() as u64), (off1, b1.len() as u64)] {
        buf.extend_from_slice(&u64::to_le_bytes(off));
        buf.extend_from_slice(&len.to_le_bytes());
    }
    buf
}

const SHARD_URI: &str = "https://data.example/packed_shards.bin";
const SHARD_PREFIX: u64 = 73;
const INDEX_BYTES: u64 = 32;

struct Shards {
    real: Vec<u8>,
    native: Vec<u8>,
    inline: Vec<u8>,
}

/// A remote, validator-stamping backend holding: decoy bytes at the logical key `arr/c/0/0`, a
/// native shard at `arr/c/0/1`, and an external container with the real shard at byte 73.
fn shard_backing() -> (ValidatedStore, Shards) {
    let shards = Shards {
        real: build_shard([101.0, 102.0], [201.0, 202.0], 0),
        native: build_shard([301.0, 302.0], [401.0, 402.0], 0),
        inline: build_shard([501.0, 502.0], [601.0, 602.0], 0),
    };
    let decoy = build_shard([-999.0, -998.0], [-997.0, -996.0], 16);
    let mut container = vec![0x55u8; SHARD_PREFIX as usize];
    container.extend_from_slice(&shards.real);
    container.extend(std::iter::repeat_n(0x66u8, 111));

    let mut mem = MemoryStore::new();
    mem.insert("arr/c/0/0", decoy);
    mem.insert("arr/c/0/1", shards.native.clone());
    mem.insert(SHARD_URI, container);
    let backing = ValidatedStore {
        rec: RecordingStore::new(mem, Origin::Remote),
        validator: "rev-1",
    };
    (backing, shards)
}

fn shard_store() -> (VirtualStore<ValidatedStore, MapResolver>, Shards) {
    let (backing, shards) = shard_backing();
    let map = resolver([
        (
            "arr/c/0/0",
            ext_slice(SHARD_URI, SHARD_PREFIX, shards.real.len() as u64),
        ),
        ("arr/c/0/2", inline(&shards.inline)),
    ]);
    (vstore(backing, map, Unresolved::PassThrough), shards)
}

#[test]
fn mid_object_shards_read_slice_relative_and_ignore_decoys() {
    let (store, shards) = shard_store();
    let rec = &store.inner().rec;
    let real_len = shards.real.len() as u64;

    // Size probe: the slice length, answered from the manifest without a backend read.
    assert_eq!(size(&store, "arr/c/0/0").unwrap(), Some(real_len));
    assert_eq!(rec.take_calls(), vec![]);

    // Shard-index tail: slice-relative coordinates, translated to one absolute ranged read.
    let tail = read(
        &store,
        "arr/c/0/0",
        with_range(GetRange::Suffix(INDEX_BYTES)),
    )
    .unwrap()
    .expect("virtual shard tail");
    assert_eq!(tail.total_size, Some(real_len));
    let start = tail.total_size.unwrap() - tail.bytes.len() as u64;
    assert_eq!(start, real_len - INDEX_BYTES);
    assert_eq!(&tail.bytes[..], &shards.real[start as usize..]);
    assert_eq!(tail.validator.as_deref(), Some("rev-1"));
    assert_eq!(
        rec.take_calls(),
        vec![Call::External(
            SHARD_URI.into(),
            Some(GetRange::Bounded(br(
                SHARD_PREFIX + real_len - INDEX_BYTES,
                INDEX_BYTES
            )))
        )]
    );

    // Several ranges of the virtual shard: one batched external call, offsets translated.
    let batched = read_ranges(
        &store,
        "arr/c/0/0",
        &[br(0, 8), br(8, 8)],
        GetOptions::default(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        batched,
        vec![shards.real[0..8].to_vec(), shards.real[8..16].to_vec()]
    );
    assert_eq!(
        rec.take_calls(),
        vec![Call::ExternalRanges(
            SHARD_URI.into(),
            vec![br(SHARD_PREFIX, 8), br(SHARD_PREFIX + 8, 8)]
        )]
    );

    // Whole reads return the REAL embedded shard, never the decoy at the logical key; the
    // unlisted native shard passes through to the backing store.
    assert_eq!(get(&store, "arr/c/0/0").unwrap(), Some(shards.real.clone()));
    let bulk = get_many(&store, &["arr/c/0/0", "arr/c/0/2", "arr/c/0/1"]).unwrap();
    assert_eq!(
        bulk,
        vec![
            Some(shards.real.clone()),
            Some(shards.inline.clone()),
            Some(shards.native.clone())
        ]
    );
    assert_eq!(get(&store, "arr/c/0/1").unwrap(), Some(shards.native));
    let calls = rec.take_calls();
    assert!(
        calls.iter().all(|c| c.target() != "arr/c/0/0"),
        "decoy key was read: {calls:?}"
    );
}

#[test]
fn native_pass_through_shards_preserve_validators_and_detect_stale_ones() {
    let (store, shards) = shard_store();
    let native_len = shards.native.len() as u64;

    let tail = read(
        &store,
        "arr/c/0/1",
        with_range(GetRange::Suffix(INDEX_BYTES)),
    )
    .unwrap()
    .expect("native shard tail");
    assert_eq!(tail.total_size, Some(native_len));
    assert_eq!(
        &tail.bytes[..],
        &shards.native[(native_len - INDEX_BYTES) as usize..]
    );
    assert_eq!(tail.validator.as_deref(), Some("rev-1"));

    let head = read(&store, "arr/c/0/1", bounded(0, 8)).unwrap().unwrap();
    assert_eq!(&head.bytes[..], &shards.native[..8]);
    assert_eq!(head.validator.as_deref(), Some("rev-1"));

    // The current validator is accepted; a stale one is `SourceChanged` on single and batched
    // reads.
    let fresh = read(&store, "arr/c/0/1", bounded(0, 8).with_if_match("rev-1")).unwrap();
    assert_eq!(&fresh.unwrap().bytes[..], &shards.native[..8]);
    assert_eq!(
        kind_of(read(
            &store,
            "arr/c/0/1",
            bounded(0, 8).with_if_match("rev-0")
        )),
        ErrorKind::SourceChanged
    );
    assert_eq!(
        kind_of(read_ranges(
            &store,
            "arr/c/0/1",
            &[br(0, 8)],
            GetOptions::default().with_if_match("rev-0")
        )),
        ErrorKind::SourceChanged
    );
    assert_eq!(
        read_ranges(
            &store,
            "arr/c/0/1",
            &[br(0, 8)],
            GetOptions::default().with_if_match("rev-1")
        )
        .unwrap(),
        Some(vec![shards.native[..8].to_vec()])
    );
}

#[test]
fn inline_shards_slice_locally() {
    let (store, shards) = shard_store();
    let inline_len = shards.inline.len() as u64;

    assert_eq!(size(&store, "arr/c/0/2").unwrap(), Some(inline_len));
    let tail = read(
        &store,
        "arr/c/0/2",
        with_range(GetRange::Suffix(INDEX_BYTES)),
    )
    .unwrap()
    .expect("inline shard tail");
    assert_eq!(tail.total_size, Some(inline_len));
    let start = inline_len - tail.bytes.len() as u64;
    assert_eq!(start, inline_len - INDEX_BYTES);
    assert_eq!(&tail.bytes[..], &shards.inline[start as usize..]);
    assert_eq!(tail.validator, None);
    assert_eq!(
        get_range(&store, "arr/c/0/2", 8, 16).unwrap(),
        Some(shards.inline[8..16].to_vec())
    );
    assert_eq!(store.inner().rec.call_count(), 0);
}

#[cfg(feature = "kerchunk")]
#[test]
fn kerchunk_mid_object_shard_reads_slice_relative_and_ignores_decoys() {
    let (backing, shards) = shard_backing();
    let real_len = shards.real.len() as u64;
    let manifest = serde_json::json!({
        "version": 1,
        "refs": { "arr/c/0/0": [SHARD_URI, SHARD_PREFIX, real_len] }
    });
    let kc = crate::KerchunkStore::builder(backing)
        .manifest_uri("https://data.example/refs.json")
        .parse(&serde_json::to_vec(&manifest).unwrap())
        .unwrap();

    assert_eq!(size(&kc, "arr/c/0/0").unwrap(), Some(real_len));
    let tail = read(&kc, "arr/c/0/0", with_range(GetRange::Suffix(INDEX_BYTES)))
        .unwrap()
        .expect("kerchunk shard tail");
    assert_eq!(tail.total_size, Some(real_len));
    assert_eq!(real_len - tail.bytes.len() as u64, real_len - INDEX_BYTES);
    assert_eq!(tail.validator.as_deref(), Some("rev-1"));
    // First inner chunk of the embedded shard, in slice-relative coordinates.
    assert_eq!(
        get_range(&kc, "arr/c/0/0", 0, 8).unwrap(),
        Some(f32_bytes(&[101.0, 102.0]))
    );
    assert_eq!(get(&kc, "arr/c/0/0").unwrap(), Some(shards.real));
    // Kerchunk has no pass-through: the native shard's key is a hole for this manifest.
    assert_eq!(get(&kc, "arr/c/0/1").unwrap(), None);
    let calls = kc.inner().rec.take_calls();
    assert!(
        calls.iter().all(|c| c.target() == SHARD_URI),
        "manifest-less key or decoy read: {calls:?}"
    );
}

#[test]
fn store_locations_are_read_without_re_resolution() {
    let mut mem = MemoryStore::new();
    mem.insert("B", b"backing-bytes-at-B".to_vec());
    let store = vstore(
        mem,
        resolver([
            ("A", store_whole("B")),
            ("B", inline(b"inline-decoy-at-B")),
            ("C", store_slice("B", 8, 5)),
        ]),
        Unresolved::Missing,
    );

    // `A` reads the backing object `B`, not the resolver's inline decoy for logical key `B`.
    assert_eq!(
        get_many(&store, &["A", "B", "C"]).unwrap(),
        vec![
            Some(b"backing-bytes-at-B".to_vec()),
            Some(b"inline-decoy-at-B".to_vec()),
            Some(b"bytes".to_vec())
        ]
    );
    assert_eq!(
        get(&store, "A").unwrap(),
        Some(b"backing-bytes-at-B".to_vec())
    );
    assert_eq!(
        get(&store, "B").unwrap(),
        Some(b"inline-decoy-at-B".to_vec())
    );
    assert_eq!(get(&store, "C").unwrap(), Some(b"bytes".to_vec()));
}

// ---------------------------------------------------------------------------------------------
// Ranged store slices: validators and offset arithmetic
// ---------------------------------------------------------------------------------------------

#[test]
fn ranged_store_slices_pass_validators_through_and_reject_stale_ones() {
    // 10-byte prefix + 8-byte slice "ABCDEFGH" + 6-byte suffix.
    let mut mem = MemoryStore::new();
    mem.insert("chunks/cid0", b"0123456789ABCDEFGHzzzzzz".to_vec());
    let backing = ValidatedStore {
        rec: RecordingStore::new(mem, Origin::Local),
        validator: "rev-2",
    };
    let store = vstore(
        backing,
        resolver([("arr/c/0/0", store_slice("chunks/cid0", 10, 8))]),
        Unresolved::Missing,
    );
    let rec = &store.inner().rec;

    // A sub-range is translated to absolute coordinates; the backend's validator is passed
    // through (not dropped) and the total size is the slice length.
    let got = read(&store, "arr/c/0/0", bounded(2, 6)).unwrap().unwrap();
    assert_eq!(&got.bytes[..], b"CDEF");
    assert_eq!(got.validator.as_deref(), Some("rev-2"));
    assert_eq!(got.total_size, Some(8));
    assert_eq!(
        rec.take_calls(),
        vec![Call::Get(
            "chunks/cid0".into(),
            Some(GetRange::Bounded(br(12, 4)))
        )]
    );
    let whole = read(&store, "arr/c/0/0", GetOptions::default())
        .unwrap()
        .unwrap();
    assert_eq!(
        (&whole.bytes[..], whole.validator.as_deref()),
        (&b"ABCDEFGH"[..], Some("rev-2"))
    );

    // Matching validator succeeds; a stale one is `SourceChanged`.
    let ok = read(&store, "arr/c/0/0", bounded(2, 6).with_if_match("rev-2")).unwrap();
    assert_eq!(&ok.unwrap().bytes[..], b"CDEF");
    assert_eq!(
        kind_of(read(
            &store,
            "arr/c/0/0",
            bounded(2, 6).with_if_match("rev-1")
        )),
        ErrorKind::SourceChanged
    );

    // Unconditional zero-length range inside a known extent still never reaches the backend.
    rec.take_calls();
    let empty = read(&store, "arr/c/0/0", bounded(3, 3)).unwrap().unwrap();
    assert!(empty.bytes.is_empty());
    assert_eq!(rec.call_count(), 0);

    // Conditional zero-length range consults the backend to enforce `if_match`.
    assert_eq!(
        kind_of(read(
            &store,
            "arr/c/0/0",
            bounded(3, 3).with_if_match("rev-1")
        )),
        ErrorKind::SourceChanged
    );
    let empty_fresh = read(&store, "arr/c/0/0", bounded(3, 3).with_if_match("rev-2"))
        .unwrap()
        .unwrap();
    assert!(empty_fresh.bytes.is_empty());
    assert_eq!(empty_fresh.total_size, Some(8));
    assert_eq!(empty_fresh.validator.as_deref(), Some("rev-2"));
    assert_eq!(
        kind_of(read_ranges(
            &store,
            "arr/c/0/0",
            &[br(3, 0), br(8, 0)],
            GetOptions::default().with_if_match("rev-1")
        )),
        ErrorKind::SourceChanged
    );
    assert_eq!(
        read_ranges(
            &store,
            "arr/c/0/0",
            &[br(3, 0), br(8, 0)],
            GetOptions::default().with_if_match("rev-2")
        )
        .unwrap(),
        Some(vec![vec![], vec![]])
    );

    // Batched ranges: stale validator rejected; matching validator returns translated slices
    // from one coalesced backend call.
    assert_eq!(
        kind_of(read_ranges(
            &store,
            "arr/c/0/0",
            &[br(0, 4), br(4, 4)],
            GetOptions::default().with_if_match("rev-1")
        )),
        ErrorKind::SourceChanged
    );
    rec.take_calls();
    let batch = read_ranges(
        &store,
        "arr/c/0/0",
        &[br(0, 4), br(4, 4)],
        GetOptions::default().with_if_match("rev-2"),
    )
    .unwrap();
    assert_eq!(batch, Some(vec![b"ABCD".to_vec(), b"EFGH".to_vec()]));
    assert_eq!(
        rec.take_calls(),
        vec![Call::Ranges(
            "chunks/cid0".into(),
            vec![br(10, 4), br(14, 4)]
        )]
    );

    assert_eq!(
        get_many(&store, &["arr/c/0/0"]).unwrap(),
        vec![Some(b"ABCDEFGH".to_vec())]
    );
}

#[test]
fn base_offset_overflow_is_rejected_at_byte_range_construction() {
    // Overflowing base + length can no longer be expressed: construction refuses it.
    assert_eq!(
        ByteRange::from_offset_len(u64::MAX - 1, 4)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ByteRange::from_offset_len(u64::MAX, 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ByteRange::from_bounds(6, 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // The largest representable slice works and sub-range arithmetic cannot overflow: size
    // probes and out-of-bounds sub-ranges are answered without a backend read.
    let rec = recording(&[("chunks/cid0", b"0123".as_slice())], Origin::Local);
    let store = vstore(
        rec,
        resolver([("k", store_slice("chunks/cid0", u64::MAX - 4, 4))]),
        Unresolved::Missing,
    );
    assert_eq!(size(&store, "k").unwrap(), Some(4));
    assert_eq!(
        kind_of(get_range(&store, "k", 2, 6)),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        kind_of(get_range(&store, "k", 6, 2)),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        kind_of(read_ranges(&store, "k", &[br(3, 2)], GetOptions::default())),
        ErrorKind::InvalidInput
    );
    assert_eq!(store.inner().call_count(), 0);
    // An in-bounds sub-range goes to the backend at the absolute offset (which this backend
    // object is too short for).
    assert_eq!(
        kind_of(get_range(&store, "k", 0, 1)),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        store.inner().take_calls(),
        vec![Call::Get(
            "chunks/cid0".into(),
            Some(GetRange::Bounded(br(u64::MAX - 4, 1)))
        )]
    );
}

#[cfg(feature = "kerchunk")]
#[test]
fn kerchunk_overflowing_reference_is_rejected_at_parse() {
    let manifest = serde_json::json!({
        "version": 1,
        "refs": { "a/0": ["https://data.example/x.bin", u64::MAX - 1, 4] }
    });
    let err = crate::KerchunkStore::builder(MemoryStore::new())
        .manifest_uri("https://data.example/refs.json")
        .parse(&serde_json::to_vec(&manifest).unwrap())
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidMetadata);
}

// ---------------------------------------------------------------------------------------------
// Whole-object locations
// ---------------------------------------------------------------------------------------------

/// Each read of a whole-object external location is exactly one backend call carrying the
/// caller's range, so a transport can serve (or cache) it as it sees fit.
fn check_whole_object_external_reads(
    store: &(impl Store + ?Sized),
    rec: &RecordingStore,
    uri: &str,
) {
    let key = "arr/c/0/0";
    let shard = build_shard([11.0, 12.0], [21.0, 22.0], 0);
    rec.take_calls();

    let tail = read(store, key, with_range(GetRange::Suffix(32)))
        .unwrap()
        .unwrap();
    assert_eq!(tail.total_size, Some(48));
    assert_eq!(tail.total_size.unwrap() - tail.bytes.len() as u64, 16);
    assert_eq!(&tail.bytes[..], &shard[16..]);
    assert_eq!(
        rec.take_calls(),
        vec![Call::External(uri.into(), Some(GetRange::Suffix(32)))]
    );

    assert_eq!(
        get_range(store, key, 0, 8).unwrap(),
        Some(f32_bytes(&[11.0, 12.0]))
    );
    assert_eq!(
        rec.take_calls(),
        vec![Call::External(
            uri.into(),
            Some(GetRange::Bounded(br(0, 8)))
        )]
    );

    let batch = read_ranges(store, key, &[br(0, 8), br(8, 8)], GetOptions::default()).unwrap();
    assert_eq!(
        batch,
        Some(vec![f32_bytes(&[11.0, 12.0]), f32_bytes(&[21.0, 22.0])])
    );
    assert_eq!(
        rec.take_calls(),
        vec![Call::ExternalRanges(uri.into(), vec![br(0, 8), br(8, 8)])]
    );

    assert_eq!(get(store, key).unwrap(), Some(shard.clone()));
    assert_eq!(rec.take_calls(), vec![Call::External(uri.into(), None)]);
    assert_eq!(get_many(store, &[key]).unwrap(), vec![Some(shard)]);
    assert_eq!(rec.take_calls(), vec![Call::External(uri.into(), None)]);

    // The extent is unknown, so even an empty range is forwarded.
    assert_eq!(get_range(store, key, 0, 0).unwrap(), Some(vec![]));
    assert_eq!(rec.call_count(), 1);
}

#[test]
fn whole_object_external_reads_forward_each_request_once() {
    let uri = "https://data.example/shards/c_0_0.bin";
    let shard = build_shard([11.0, 12.0], [21.0, 22.0], 0);
    let rec = recording(&[(uri, shard.as_slice())], Origin::Remote);
    let store = vstore(
        rec,
        resolver([("arr/c/0/0", ext_whole(uri))]),
        Unresolved::Missing,
    );
    check_whole_object_external_reads(&store, store.inner(), uri);
}

#[cfg(feature = "kerchunk")]
#[test]
fn kerchunk_whole_object_shard_forwards_each_request_once() {
    let uri = "https://data.example/shards/c_0_0.bin";
    let shard = build_shard([11.0, 12.0], [21.0, 22.0], 0);
    let rec = recording(&[(uri, shard.as_slice())], Origin::Remote);
    let manifest = serde_json::json!({ "version": 1, "refs": { "arr/c/0/0": [uri] } });
    let kc = crate::KerchunkStore::builder(rec)
        .manifest_uri("https://data.example/refs.json")
        .parse(&serde_json::to_vec(&manifest).unwrap())
        .unwrap();
    check_whole_object_external_reads(&kc, kc.inner(), uri);
}

#[test]
fn whole_object_responses_are_checked_against_the_request() {
    // `BigNativeStore` ignores the requested range and returns all 64 bytes.
    let store = vstore(
        BigNativeStore,
        resolver([("v/0", store_whole("raw"))]),
        Unresolved::Missing,
    );
    assert_eq!(kind_of(get_range(&store, "v/0", 0, 8)), ErrorKind::Backend);
    assert_eq!(
        kind_of(read(&store, "v/0", with_range(GetRange::Suffix(8)))),
        ErrorKind::Backend
    );
    assert_eq!(get(&store, "v/0").unwrap(), Some(vec![0u8; 64]));
}

// ---------------------------------------------------------------------------------------------
// Coalescing
// ---------------------------------------------------------------------------------------------

#[test]
fn sixty_four_chunk_window_fetches_in_coalesced_batches() {
    let uri = "https://data.example/chunks";
    let bytes: Vec<u8> = (0u8..64).collect();
    let rec = recording(
        &[
            (uri, bytes.as_slice()),
            ("packed/a", &bytes[..32]),
            ("packed/b", &bytes[32..]),
        ],
        Origin::Remote,
    );
    let mut entries = Vec::new();
    for i in 0..64u64 {
        entries.push((format!("v/{}.{}", i / 8, i % 8), ext_slice(uri, i, 1)));
        let backing = if i < 32 { "packed/a" } else { "packed/b" };
        entries.push((
            format!("s/{}.{}", i / 8, i % 8),
            store_slice(backing, i % 32, 1),
        ));
    }
    let store = vstore(rec, resolver(entries), Unresolved::Missing);
    let rec = store.inner();
    let concurrency = 64;
    let v_keys_owned: Vec<String> = (0..64).map(|i| format!("v/{}.{}", i / 8, i % 8)).collect();
    let s_keys_owned: Vec<String> = (0..64).map(|i| format!("s/{}.{}", i / 8, i % 8)).collect();
    let v_keys: Vec<&str> = v_keys_owned.iter().map(String::as_str).collect();
    let s_keys: Vec<&str> = s_keys_owned.iter().map(String::as_str).collect();
    let expected: Vec<Option<Bytes>> = (0u8..64).map(|i| Some(Bytes::from(vec![i]))).collect();

    // Four windows of 16 keys: each coalesces into one external range request.
    let mut out = Vec::new();
    for window in v_keys.chunks(16) {
        out.extend(run(store.get_many(window, concurrency)).unwrap());
    }
    assert_eq!(out, expected);
    let calls = rec.take_calls();
    assert_eq!(calls.len(), 4, "{calls:?}");
    for (w, call) in calls.iter().enumerate() {
        let ranges: Vec<ByteRange> = (0..16).map(|i| br(w as u64 * 16 + i, 1)).collect();
        assert_eq!(call, &Call::ExternalRanges(uri.into(), ranges));
    }

    // One window of all 64: a single request.
    assert_eq!(run(store.get_many(&v_keys, concurrency)).unwrap(), expected);
    assert_eq!(rec.take_calls().len(), 1);

    // Ranged store slices coalesce per backing key.
    assert_eq!(run(store.get_many(&s_keys, concurrency)).unwrap(), expected);
    let mut calls = rec.take_calls();
    calls.sort_by(|a, b| a.target().cmp(b.target()));
    let ranges: Vec<ByteRange> = (0..32).map(|i| br(i, 1)).collect();
    assert_eq!(
        calls,
        vec![
            Call::Ranges("packed/a".into(), ranges.clone()),
            Call::Ranges("packed/b".into(), ranges)
        ]
    );

    // A mixed batch: one call per distinct target; an empty batch makes none.
    let mixed: Vec<&str> = v_keys.iter().chain(&s_keys).copied().collect();
    let got = run(store.get_many(&mixed, concurrency)).unwrap();
    assert_eq!(got, [expected.clone(), expected].concat());
    assert_eq!(rec.take_calls().len(), 3);
    assert_eq!(run(store.get_many(&[], concurrency)).unwrap(), vec![]);
    assert_eq!(rec.call_count(), 0);
}

// ---------------------------------------------------------------------------------------------
// Unresolved keys
// ---------------------------------------------------------------------------------------------

#[test]
fn batch_and_single_key_reads_agree_on_unresolved_keys() {
    let mut inner = MemoryStore::new();
    inner.insert("plain/0", vec![9, 9]);
    let keys = ["plain/0", "virt/0", "nowhere/0"];

    for (mode, expected) in [
        (
            Unresolved::PassThrough,
            vec![Some(vec![9, 9]), Some(vec![1, 2]), None],
        ),
        (Unresolved::Missing, vec![None, Some(vec![1, 2]), None]),
    ] {
        let store = vstore(inner.clone(), resolver([("virt/0", inline(&[1, 2]))]), mode);
        assert_eq!(store.unresolved(), mode);
        let singles: Vec<Option<Vec<u8>>> = keys.iter().map(|k| get(&store, k).unwrap()).collect();
        assert_eq!(singles, expected, "{mode:?}: get");
        assert_eq!(
            get_many(&store, &keys).unwrap(),
            expected,
            "{mode:?}: get_many"
        );
        // Range reads agree too.
        let ranged: Vec<Option<Vec<u8>>> = keys
            .iter()
            .map(|k| {
                read_ranges(&store, k, &[br(0, 2)], GetOptions::default())
                    .unwrap()
                    .map(|mut v| v.remove(0))
            })
            .collect();
        assert_eq!(ranged, expected, "{mode:?}: get_ranges");
    }
}

// ---------------------------------------------------------------------------------------------
// Per-read cap
// ---------------------------------------------------------------------------------------------

#[test]
fn cap_applies_to_whole_objects_from_an_uncapped_backend() {
    // A backend that ignores `max_bytes`: the pipeline re-checks what comes back, for
    // pass-through keys and whole-object store locations alike.
    let limits = ReadLimits::default().with_max_chunk_bytes(16);
    let store = VirtualStore::builder(BigNativeStore, resolver([("v/0", store_whole("raw"))]))
        .unresolved(Unresolved::PassThrough)
        .limits(limits)
        .build();
    for key in ["a/0", "v/0"] {
        assert_eq!(
            kind_of(get_many(&store, &[key])),
            ErrorKind::LimitExceeded,
            "{key}"
        );
        assert_eq!(kind_of(get(&store, key)), ErrorKind::LimitExceeded, "{key}");
    }
    // A plain store has no cap of its own: limits belong to virtual stores.
    assert_eq!(
        get_many(&BigNativeStore, &["a/0"]).unwrap(),
        vec![Some(vec![0u8; 64])]
    );
}

#[test]
fn per_read_cap_applies_on_every_path_and_location() {
    let payload: Vec<u8> = (0u8..16).collect();
    let uri = "https://data.example/blob.bin";
    let rec = recording(
        &[(uri, payload.as_slice()), ("blob", payload.as_slice())],
        Origin::Remote,
    );
    let store = VirtualStore::builder(
        rec,
        resolver([
            ("inline", inline(&payload)),
            ("store_slice", store_slice("blob", 0, 16)),
            ("store_whole", store_whole("blob")),
            ("ext_slice", ext_slice(uri, 0, 16)),
            ("ext_whole", ext_whole(uri)),
        ]),
    )
    .limits(ReadLimits::default().with_max_chunk_bytes(8))
    .build();
    let rec = store.inner();

    for key in [
        "inline",
        "store_slice",
        "store_whole",
        "ext_slice",
        "ext_whole",
    ] {
        let known_extent = !key.ends_with("_whole");
        // Whole reads materialise 16 > 8 bytes.
        assert_eq!(
            kind_of(get(&store, key)),
            ErrorKind::LimitExceeded,
            "get {key}"
        );
        assert_eq!(
            kind_of(get_many(&store, &[key])),
            ErrorKind::LimitExceeded,
            "get_many {key}"
        );
        if known_extent {
            assert_eq!(
                rec.take_calls(),
                vec![],
                "{key}: cap must precede the backend read"
            );
        }
        rec.take_calls();
        // Ranges over the cap are refused before any backend read.
        assert_eq!(
            kind_of(get_range(&store, key, 0, 9)),
            ErrorKind::LimitExceeded,
            "{key}"
        );
        assert_eq!(
            kind_of(read_ranges(
                &store,
                key,
                &[br(0, 4), br(0, 9)],
                GetOptions::default()
            )),
            ErrorKind::LimitExceeded,
            "get_ranges {key}"
        );
        assert_eq!(rec.take_calls(), vec![], "{key}");
        // Reads within the cap succeed, including a small suffix of an oversized chunk.
        assert_eq!(
            get_range(&store, key, 8, 16).unwrap(),
            Some(payload[8..].to_vec())
        );
        let tail = read(&store, key, with_range(GetRange::Suffix(4)))
            .unwrap()
            .unwrap();
        assert_eq!(
            (&tail.bytes[..], tail.total_size),
            (&payload[12..], Some(16)),
            "{key}"
        );
        assert_eq!(
            read_ranges(&store, key, &[br(0, 8), br(8, 8)], GetOptions::default()).unwrap(),
            Some(vec![payload[..8].to_vec(), payload[8..].to_vec()]),
            "{key}"
        );

        // `max_bytes` lowers the cap but never raises it.
        assert_eq!(
            kind_of(read(&store, key, bounded(0, 8).with_max_bytes(4))),
            ErrorKind::LimitExceeded,
            "{key}"
        );
        assert_eq!(
            kind_of(read_ranges(
                &store,
                key,
                &[br(0, 5)],
                GetOptions::default().with_max_bytes(4)
            )),
            ErrorKind::LimitExceeded,
            "{key}"
        );
        assert_eq!(
            kind_of(read(&store, key, bounded(0, 9).with_max_bytes(1 << 20))),
            ErrorKind::LimitExceeded,
            "{key}"
        );
        let ok = read(&store, key, bounded(0, 4).with_max_bytes(4))
            .unwrap()
            .unwrap();
        assert_eq!(&ok.bytes[..], &payload[..4]);
        rec.take_calls();
    }

    // Every cap check in a batch happens before the first backend read.
    let small = VirtualStore::builder(
        recording(
            &[(uri, payload.as_slice()), ("blob", payload.as_slice())],
            Origin::Remote,
        ),
        resolver([
            ("a", ext_slice(uri, 0, 4)),
            ("b", store_slice("blob", 0, 4)),
            ("c", inline(&payload[..4])),
            ("big", store_slice("blob", 0, 16)),
        ]),
    )
    .limits(ReadLimits::default().with_max_chunk_bytes(8))
    .build();
    assert_eq!(
        kind_of(get_many(&small, &["a", "b", "c", "big"])),
        ErrorKind::LimitExceeded
    );
    assert_eq!(small.inner().call_count(), 0);
    assert_eq!(
        get_many(&small, &["a", "b", "c"]).unwrap(),
        vec![Some(payload[..4].to_vec()); 3]
    );
}

#[test]
fn wrapper_get_external_paths_enforce_cap_and_reauthorize() {
    let limits = ReadLimits::default().with_max_chunk_bytes(16);
    let any_path = EndpointPolicy::default().local_targets(LocalTargets::AnyPath);
    let store = VirtualStore::builder(
        recording(&[("/tmp/x", &[7u8; 32][..])], Origin::Local),
        resolver(Vec::<(String, ChunkLocation)>::new()),
    )
    .endpoints(any_path.clone())
    .limits(limits.clone())
    .build();
    let rec = store.inner();
    let auth = any_path.authorize(Origin::Local, "/tmp/x").unwrap();
    let cap = store.limits().max_chunk_bytes() as u64;

    let err =
        run(store.get_external_ranges(&auth, &[br(0, 4), br(0, cap + 1)], GetOptions::default()))
            .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    let opts = with_range(GetRange::Bounded(br(0, cap + 1)));
    assert_eq!(
        kind_of(run(store.get_external(&auth, opts))),
        ErrorKind::LimitExceeded
    );
    assert_eq!(rec.call_count(), 0);
    // A whole 32-byte object exceeds the cap (refused by the backend via `max_bytes`).
    assert_eq!(
        kind_of(run(store.get_external(&auth, GetOptions::default()))),
        ErrorKind::LimitExceeded
    );
    rec.take_calls();
    // Within the cap: one backend call.
    let got = run(store.get_external_ranges(&auth, &[br(0, 4), br(4, 4)], GetOptions::default()))
        .unwrap();
    assert_eq!(got, Some(vec![Bytes::from(vec![7u8; 4]); 2]));
    assert_eq!(rec.take_calls().len(), 1);
    // `max_bytes` lowers the cap on `get_external` too.
    let opts = with_range(GetRange::Bounded(br(0, 8))).with_max_bytes(4);
    assert_eq!(
        kind_of(run(store.get_external(&auth, opts))),
        ErrorKind::LimitExceeded
    );
    // Overflowing ranges are unrepresentable.
    assert_eq!(
        ByteRange::from_offset_len(u64::MAX, 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // A capability minted under a more permissive policy is re-checked under the wrapper's.
    for strict in [
        VirtualStore::builder(
            recording(&[("/tmp/x", &[7u8; 4][..])], Origin::Local),
            resolver(Vec::<(String, ChunkLocation)>::new()),
        )
        .limits(limits.clone())
        .build(),
        VirtualStore::builder(
            recording(&[("/tmp/x", &[7u8; 4][..])], Origin::Remote),
            resolver(Vec::<(String, ChunkLocation)>::new()),
        )
        .endpoints(any_path.clone())
        .limits(limits.clone())
        .build(),
    ] {
        assert_eq!(
            kind_of(run(strict.get_external(&auth, GetOptions::default()))),
            ErrorKind::Forbidden
        );
        assert_eq!(
            kind_of(run(strict.get_external_ranges(
                &auth,
                &[br(0, 4)],
                GetOptions::default()
            ))),
            ErrorKind::Forbidden
        );
        assert_eq!(strict.inner().call_count(), 0);
    }
}

// ---------------------------------------------------------------------------------------------
// Empty ranges, suffixes, bounds
// ---------------------------------------------------------------------------------------------

#[test]
fn empty_ranges_inside_known_extents_never_touch_the_backend() {
    // The backend holds none of the targets: any read would fail.
    let rec = recording(&[], Origin::Remote);
    let store = vstore(
        rec,
        resolver([
            ("store_slice", store_slice("chunks/x", 4, 8)),
            ("ext_slice", ext_slice("https://data.example/x.bin", 4, 8)),
            ("inline", inline(b"abcdefgh")),
            ("empty_slice", store_slice("chunks/x", 4, 0)),
            ("empty_ext", ext_slice("https://data.example/x.bin", 4, 0)),
        ]),
        Unresolved::Missing,
    );
    let rec = store.inner();

    for key in ["store_slice", "ext_slice", "inline"] {
        let got = read(&store, key, bounded(3, 3)).unwrap().unwrap();
        assert!(got.bytes.is_empty(), "{key}");
        assert_eq!(got.total_size, Some(8), "{key}");
        assert_eq!(
            read_ranges(&store, key, &[br(3, 0), br(8, 0)], GetOptions::default()).unwrap(),
            Some(vec![vec![], vec![]]),
            "{key}"
        );
        assert_eq!(
            read_ranges(&store, key, &[], GetOptions::default()).unwrap(),
            Some(vec![])
        );
        assert_eq!(size(&store, key).unwrap(), Some(8), "{key}");
    }
    // Inline chunks have no backend target, so even conditional empty reads stay zero-I/O.
    let got = read(&store, "inline", bounded(3, 3).with_if_match("rev-x"))
        .unwrap()
        .unwrap();
    assert!(got.bytes.is_empty());
    assert_eq!(got.total_size, Some(8));
    assert_eq!(
        read_ranges(
            &store,
            "inline",
            &[br(3, 0), br(8, 0)],
            GetOptions::default().with_if_match("rev-x")
        )
        .unwrap(),
        Some(vec![vec![], vec![]])
    );
    // Zero-length locations: empty on every path.
    for key in ["empty_slice", "empty_ext"] {
        assert_eq!(get(&store, key).unwrap(), Some(vec![]), "{key}");
        assert_eq!(
            get_many(&store, &[key]).unwrap(),
            vec![Some(vec![])],
            "{key}"
        );
        assert_eq!(
            read(&store, key, with_range(GetRange::Suffix(4)))
                .unwrap()
                .unwrap()
                .bytes,
            Bytes::new()
        );
    }
    assert_eq!(rec.call_count(), 0);

    // Whole-object locations have no known extent: an empty range is forwarded.
    let rec = recording(&[("chunks/x", b"abc".as_slice())], Origin::Local);
    let store = vstore(
        rec,
        resolver([("w", store_whole("chunks/x"))]),
        Unresolved::Missing,
    );
    assert_eq!(get_range(&store, "w", 1, 1).unwrap(), Some(vec![]));
    assert_eq!(
        store.inner().take_calls(),
        vec![Call::Get(
            "chunks/x".into(),
            Some(GetRange::Bounded(br(1, 0)))
        )]
    );
}

#[test]
fn suffix_reads_on_every_location_kind() {
    let payload = b"0123456789abcdef";
    let uri = "https://data.example/blob.bin";
    let container = [b"PREFIX".as_slice(), payload, b"SUFFIX"].concat();
    let rec = recording(
        &[
            (uri, container.as_slice()),
            ("blob", container.as_slice()),
            ("whole", payload.as_slice()),
        ],
        Origin::Remote,
    );
    let store = vstore(
        rec,
        resolver([
            ("inline", inline(payload)),
            ("store_slice", store_slice("blob", 6, 16)),
            ("store_whole", store_whole("whole")),
            ("ext_slice", ext_slice(uri, 6, 16)),
        ]),
        Unresolved::Missing,
    );
    let rec = store.inner();
    for key in ["inline", "store_slice", "store_whole", "ext_slice"] {
        for (n, want) in [
            (4u64, &payload[12..]),
            (16, &payload[..]),
            (100, &payload[..]),
        ] {
            let got = read(&store, key, with_range(GetRange::Suffix(n)))
                .unwrap()
                .unwrap();
            assert_eq!(
                (&got.bytes[..], got.total_size),
                (want, Some(16)),
                "{key} suffix {n}"
            );
        }
        let probe = read(&store, key, with_range(GetRange::Suffix(0)))
            .unwrap()
            .unwrap();
        assert_eq!(
            (probe.bytes.len(), probe.total_size),
            (0, Some(16)),
            "{key}"
        );
    }
    // Slice suffixes are translated to absolute bounded reads; suffixes larger than the slice
    // never read past it.
    let calls = rec.take_calls();
    assert!(calls.contains(&Call::Get(
        "blob".into(),
        Some(GetRange::Bounded(br(6 + 12, 4)))
    )));
    assert!(calls.contains(&Call::External(
        uri.into(),
        Some(GetRange::Bounded(br(6, 16)))
    )));
    assert!(calls.contains(&Call::Get("whole".into(), Some(GetRange::Suffix(100)))));
}

#[test]
fn out_of_bounds_ranges_on_known_extents_are_invalid_input() {
    let rec = recording(&[], Origin::Remote);
    let store = vstore(
        rec,
        resolver([
            ("inline", inline(b"abcdefgh")),
            ("store_slice", store_slice("chunks/x", 4, 8)),
            ("ext_slice", ext_slice("https://data.example/x.bin", 4, 8)),
        ]),
        Unresolved::Missing,
    );
    for key in ["inline", "store_slice", "ext_slice"] {
        assert_eq!(
            kind_of(get_range(&store, key, 4, 9)),
            ErrorKind::InvalidInput,
            "{key}"
        );
        assert_eq!(
            kind_of(get_range(&store, key, 9, 9)),
            ErrorKind::InvalidInput,
            "{key}"
        );
        assert_eq!(
            kind_of(read_ranges(
                &store,
                key,
                &[br(0, 4), br(6, 3)],
                GetOptions::default()
            )),
            ErrorKind::InvalidInput,
            "{key}"
        );
        let err = get_range(&store, key, 0, 9).unwrap_err();
        assert_eq!(
            (err.kind(), err.key()),
            (ErrorKind::InvalidInput, Some(key))
        );
    }
    assert_eq!(store.inner().call_count(), 0);
}

// ---------------------------------------------------------------------------------------------
// Resolver contract
// ---------------------------------------------------------------------------------------------

/// Resolves every key to the same inline payload, but `resolve_many` returns `n` locations
/// whatever the batch size.
struct MiscountingResolver(usize);

impl ChunkResolver for MiscountingResolver {
    fn resolve<'a>(
        &'a self,
        _key: &'a str,
    ) -> impl Future<Output = Result<Option<ChunkLocation>, Error>> + MaybeSend {
        future::ready(Ok(Some(inline(b"x"))))
    }

    fn resolve_many<'a>(
        &'a self,
        _keys: &'a [&'a str],
    ) -> impl Future<Output = Result<Vec<Option<ChunkLocation>>, Error>> + MaybeSend {
        future::ready(Ok(vec![Some(inline(b"x")); self.0]))
    }
}

#[test]
fn virtual_builder_defaults_to_holes_and_accepts_non_debug_resolvers() {
    let mem = MemoryStore::from([("unmapped", "payload")]);
    let builder = VirtualStore::builder(mem, MapResolver(HashMap::new()));
    assert!(format!("{builder:?}").starts_with("VirtualStoreBuilder"));
    assert_eq!(run(builder.build().read("unmapped")).unwrap(), None);
}

#[test]
fn get_many_rejects_a_resolver_returning_too_few_locations() {
    for mode in [Unresolved::Missing, Unresolved::PassThrough] {
        let store = VirtualStore::builder(MemoryStore::new(), MiscountingResolver(1))
            .unresolved(mode)
            .build();
        assert_eq!(kind_of(get_many(&store, &["a", "b"])), ErrorKind::Backend);
    }
}

#[test]
fn get_many_rejects_a_resolver_returning_too_many_locations() {
    let store = VirtualStore::builder(MemoryStore::new(), MiscountingResolver(3)).build();
    assert_eq!(kind_of(get_many(&store, &["a", "b"])), ErrorKind::Backend);
}

#[test]
fn external_slice_range_lists_honour_if_match() {
    let (store, shards) = shard_store();
    let half = shards.real.len() as u64 / 2;
    let ranges = [br(0, half), br(half, half)];
    let fresh = GetOptions::default().with_if_match("rev-1");
    let got = read_ranges(&store, "arr/c/0/0", &ranges, fresh)
        .unwrap()
        .unwrap();
    assert_eq!(got.concat(), shards.real);
    assert!(matches!(
        store.inner().rec.take_calls().as_slice(),
        [Call::ExternalRanges(..)]
    ));
    let stale = GetOptions::default().with_if_match("rev-0");
    assert_eq!(
        kind_of(read_ranges(&store, "arr/c/0/0", &ranges, stale)),
        ErrorKind::SourceChanged
    );
    // Without a validator the ranges still coalesce into one external call.
    store.inner().rec.take_calls();
    read_ranges(&store, "arr/c/0/0", &ranges, GetOptions::default()).unwrap();
    let calls = store.inner().rec.take_calls();
    assert!(
        matches!(calls.as_slice(), [Call::ExternalRanges(..)]),
        "{calls:?}"
    );
}

#[test]
fn range_lists_refuse_in_the_same_order_as_single_reads() {
    // Forbidden target + oversized range: authorization wins over the cap, as in `get`.
    let limits = ReadLimits::default().with_max_chunk_bytes(4);
    let store = VirtualStore::builder(
        recording(&[], Origin::Remote),
        resolver([
            ("evil", ext_slice("http://169.254.169.254/x", 0, 100)),
            ("small", inline(&[1, 2, 3])),
        ]),
    )
    .limits(limits)
    .build();
    assert_eq!(
        kind_of(read(&store, "evil", bounded(0, 50))),
        ErrorKind::Forbidden
    );
    assert_eq!(
        kind_of(read_ranges(
            &store,
            "evil",
            &[br(0, 50)],
            GetOptions::default()
        )),
        ErrorKind::Forbidden
    );
    // Out-of-bounds range on a known extent: bounds win over the cap, as in `get`.
    assert_eq!(
        kind_of(read(&store, "small", bounded(0, 10))),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        kind_of(read_ranges(
            &store,
            "small",
            &[br(0, 10)],
            GetOptions::default()
        )),
        ErrorKind::InvalidInput
    );
    assert_eq!(store.inner().call_count(), 0);
}

/// A backend that answers every read with two bytes while claiming a 10-byte object.
#[derive(Debug)]
struct ShortTailStore;

impl Store for ShortTailStore {
    fn get<'a>(
        &'a self,
        _key: &'a str,
        _opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        future::ready(Ok(Some(GetResult::new(vec![0u8; 2]).with_total_size(10))))
    }

    #[cfg(feature = "kerchunk")]
    async fn get_external(
        &self,
        uri: &AuthorizedUri,
        opts: GetOptions<'_>,
    ) -> Result<Option<GetResult>, Error> {
        self.get(uri.as_str(), opts).await
    }

    fn origin(&self) -> Origin {
        Origin::Local
    }
}

#[cfg(feature = "kerchunk")]
#[test]
fn truncated_whole_kerchunk_target_is_rejected() {
    let store = crate::KerchunkStore::builder(ShortTailStore)
        .manifest_uri("https://data.example/refs.json")
        .parse(br#"{"version":1,"refs":{"k":["https://data.example/blob"]}}"#)
        .unwrap();
    assert_eq!(kind_of(get(&store, "k")), ErrorKind::Backend);
    assert_eq!(kind_of(get_many(&store, &["k"])), ErrorKind::Backend);
}

#[test]
fn suffix_requires_total_size_even_for_an_exact_length_response() {
    for n in [0, 2] {
        let res = GetResult::new(vec![0; n as usize]);
        assert_eq!(
            kind_of(finish_whole("k", res, Some(GetRange::Suffix(n)), 10)),
            ErrorKind::Backend
        );
    }
}

#[test]
fn truncated_suffix_with_known_total_size_is_rejected() {
    let store = vstore(
        ShortTailStore,
        resolver([("k", store_whole("blob"))]),
        Unresolved::Missing,
    );
    // Four bytes of a 10-byte object were requested; two came back.
    assert_eq!(
        kind_of(read(&store, "k", with_range(GetRange::Suffix(4)))),
        ErrorKind::Backend
    );
    // A suffix longer than the object must return the whole 10 bytes, not two.
    assert_eq!(
        kind_of(read(&store, "k", with_range(GetRange::Suffix(100)))),
        ErrorKind::Backend
    );
}

/// Yields once to the executor so concurrently polled futures overlap deterministically.
struct YieldOnce(bool);

impl Future for YieldOnce {
    type Output = ();
    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<()> {
        if self.0 {
            std::task::Poll::Ready(())
        } else {
            self.0 = true;
            cx.waker().wake_by_ref();
            std::task::Poll::Pending
        }
    }
}

/// Backing store that tracks peak in-flight reads across `get`, `get_ranges`, and
/// `get_external`.
#[derive(Debug)]
struct ConcurrencyStore {
    inner: MemoryStore,
    in_flight: std::sync::atomic::AtomicUsize,
    max_in_flight: std::sync::atomic::AtomicUsize,
}

impl ConcurrencyStore {
    fn new(inner: MemoryStore) -> Self {
        Self {
            inner,
            in_flight: std::sync::atomic::AtomicUsize::new(0),
            max_in_flight: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn enter(&self) -> impl Drop + '_ {
        use std::sync::atomic::Ordering;
        let cur = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_in_flight.fetch_max(cur, Ordering::SeqCst);
        struct Guard<'a>(&'a std::sync::atomic::AtomicUsize);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }
        Guard(&self.in_flight)
    }

    fn take_max_in_flight(&self) -> usize {
        self.max_in_flight
            .swap(0, std::sync::atomic::Ordering::SeqCst)
    }
}

impl Store for ConcurrencyStore {
    async fn get(&self, key: &str, opts: GetOptions<'_>) -> Result<Option<GetResult>, Error> {
        let _guard = self.enter();
        YieldOnce(false).await;
        self.inner.get(key, opts).await
    }

    async fn get_ranges(
        &self,
        key: &str,
        ranges: &[ByteRange],
        opts: GetOptions<'_>,
    ) -> Result<Option<Vec<Bytes>>, Error> {
        let _guard = self.enter();
        YieldOnce(false).await;
        self.inner.get_ranges(key, ranges, opts).await
    }

    async fn get_external(
        &self,
        uri: &AuthorizedUri,
        opts: GetOptions<'_>,
    ) -> Result<Option<GetResult>, Error> {
        self.get(uri.as_str(), opts).await
    }

    fn origin(&self) -> Origin {
        Origin::Remote
    }
}

#[test]
fn default_batches_bound_in_flight_reads_and_preserve_order() {
    let key = "https://example.com/blob";
    let auth = EndpointPolicy::default()
        .authorize(Origin::Remote, key)
        .unwrap();
    let store = ConcurrencyStore::new(MemoryStore::from([(key, "abcdef")]));
    let ranges = [5, 1, 3, 0, 4, 2].map(|i| br(i, 1));
    let opts = GetOptions::default()
        .with_range(GetRange::Suffix(0))
        .with_max_bytes(1);
    let got = run(store.get_external_ranges(&auth, &ranges, opts))
        .unwrap()
        .unwrap();
    assert_eq!(got.concat(), b"fbdaec");
    assert_eq!(store.take_max_in_flight(), 4);
    let err = run(store.get_external_ranges(&auth, &[br(0, 2)], opts)).unwrap_err();
    assert_eq!(err.limit_exceeded(), Some((2, 1)));
    store.take_max_in_flight();

    for (limit, peak) in [(0, 1), (2, 2), (usize::MAX, 3)] {
        let got = run(store.get_many(&[key, "missing", key], limit)).unwrap();
        assert_eq!(
            got,
            [
                Some(Bytes::from("abcdef")),
                None,
                Some(Bytes::from("abcdef"))
            ]
        );
        assert_eq!(store.take_max_in_flight(), peak);
    }
}

#[test]
fn get_many_enforces_concurrency_limit_across_all_work_types() {
    let mut mem = MemoryStore::new();
    mem.insert("whole", b"WHOLE".to_vec());
    mem.insert("blob", b"0123456789".to_vec());
    mem.insert("https://example.com/ext.bin", b"abcdefghij".to_vec());

    let store = vstore(
        ConcurrencyStore::new(mem),
        resolver([
            ("k_whole", store_whole("whole")),
            ("k_store_a", store_slice("blob", 0, 4)),
            ("k_store_b", store_slice("blob", 6, 4)),
            ("k_ext", ext_slice("https://example.com/ext.bin", 2, 5)),
        ]),
        Unresolved::Missing,
    );

    let keys = ["k_whole", "k_store_a", "k_ext", "k_store_b"];
    let expected = vec![
        Some(Bytes::from_static(b"WHOLE")),
        Some(Bytes::from_static(b"0123")),
        Some(Bytes::from_static(b"cdefg")),
        Some(Bytes::from_static(b"6789")),
    ];

    // Concurrency 1: whole object, store slice group, and external slice group must never overlap.
    let got_1 = futures_executor::block_on(store.get_many(&keys, 1)).unwrap();
    assert_eq!(got_1, expected);
    assert_eq!(store.inner().take_max_in_flight(), 1);

    // Concurrency 2: at most 2 backing reads in flight across the 3 work items.
    let got_2 = futures_executor::block_on(store.get_many(&keys, 2)).unwrap();
    assert_eq!(got_2, expected);
    assert_eq!(store.inner().take_max_in_flight(), 2);
}

#[test]
fn get_ranges_empty_is_uniform_across_chunk_locations() {
    let rec = RecordingStore::new(MemoryStore::new(), Origin::Remote);
    let policy = EndpointPolicy::allow_prefixes(["https://example.com/"]).unwrap();
    let store = VirtualStore::builder(
        rec,
        resolver([
            ("inline", ChunkLocation::Inline(Bytes::from_static(b"abc"))),
            ("store_slice_missing", store_slice("missing_slice", 0, 4)),
            ("store_whole_missing", store_whole("missing_whole")),
            (
                "ext_slice_missing",
                ext_slice("https://example.com/missing_slice", 0, 4),
            ),
            (
                "ext_whole_missing",
                ChunkLocation::External {
                    uri: Arc::from("https://example.com/missing_whole"),
                    range: None,
                },
            ),
            (
                "ext_slice_denied",
                ext_slice("https://evil.example/secret", 0, 4),
            ),
            (
                "ext_whole_denied",
                ChunkLocation::External {
                    uri: Arc::from("https://evil.example/secret"),
                    range: None,
                },
            ),
        ]),
    )
    .endpoints(policy)
    .build();

    for key in [
        "inline",
        "store_slice_missing",
        "store_whole_missing",
        "ext_slice_missing",
        "ext_whole_missing",
    ] {
        let got = read_ranges(&store, key, &[], GetOptions::default()).unwrap();
        assert_eq!(got, Some(Vec::new()), "key={key}");
    }
    assert_eq!(
        store.inner().call_count(),
        0,
        "empty get_ranges on resolved locations should not issue backend I/O"
    );

    for key in ["ext_slice_denied", "ext_whole_denied"] {
        let err = read_ranges(&store, key, &[], GetOptions::default()).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Forbidden, "key={key}: {err}");
    }

    assert_eq!(
        read_ranges(&store, "unresolved", &[], GetOptions::default()).unwrap(),
        None
    );
}
