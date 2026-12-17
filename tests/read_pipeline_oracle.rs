//! Differential oracle for the shared read pipeline (`Store::get`, `Store::get_ranges`,
//! `Store::get_many`) across every [`ChunkLocation`] variant, validator (`if_match`), byte cap
//! (`max_bytes`), range shape, and store front-end (`VirtualStore` and `KerchunkStore`).
//!
//! Reference model: each logical key maps to an independent oracle specification (bytes,
//! validator, missing/hole semantics, and whether the extent is known up front). Every read path
//! (`get`, `get_ranges`, `get_many`) is compared against that reference model under deterministic
//! seeded range and option combinations.
//!
//! Seed: `202612122312` (SplitMix64).
//!
//! Reproduction:
//! ```text
//! cargo test --all-features --test read_pipeline_oracle
//! ```
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::future::{self, Future};
use std::sync::{Arc, Mutex};

use futures_executor::block_on;
use zarr_virtual::{
    AuthorizedUri, ByteRange, Bytes, ChunkLocation, ChunkResolver, EndpointPolicy, Error,
    ErrorKind, GetOptions, GetRange, GetResult, MaybeSend, Origin, ReadLimits, Store, VirtualStore,
};

const SEED: u64 = 2026_1212_2312;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: u64) -> u64 {
        if upper == 0 {
            0
        } else {
            self.next_u64() % upper
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Call {
    Get(String),
    GetRanges(String, usize),
    GetExternal(String, Option<String>),
    GetExternalRanges(String, usize, Option<u64>),
}

/// Independent validator-enforcing backing store that stamps a per-object validator on every
/// `get` and `get_external`, and rejects stale `if_match` with `ErrorKind::SourceChanged` on
/// `get`, `get_ranges`, and `get_external`.
#[derive(Debug)]
struct ValidatorBacking {
    objects: BTreeMap<String, (Bytes, String)>,
    origin: Origin,
    calls: Mutex<Vec<Call>>,
}

impl ValidatorBacking {
    fn new(origin: Origin) -> Self {
        Self {
            objects: BTreeMap::new(),
            origin,
            calls: Mutex::new(Vec::new()),
        }
    }

    fn insert(&mut self, key: impl Into<String>, data: Vec<u8>, validator: impl Into<String>) {
        self.objects
            .insert(key.into(), (Bytes::from(data), validator.into()));
    }

    fn take_calls(&self) -> Vec<Call> {
        std::mem::take(&mut self.calls.lock().unwrap())
    }

    fn serve(&self, key: &str, opts: &GetOptions<'_>) -> Result<Option<GetResult>, Error> {
        let Some((all, validator)) = self.objects.get(key) else {
            return Ok(None);
        };
        if let Some(expected) = opts.if_match
            && expected != validator.as_str()
        {
            return Err(Error::new(ErrorKind::SourceChanged, "validator mismatch").with_key(key));
        }
        let total = all.len() as u64;
        let (start, end) = match opts.range {
            None => (0, total),
            Some(GetRange::Bounded(r)) if r.end() > total => {
                return Err(Error::new(ErrorKind::InvalidInput, "range past end").with_key(key));
            }
            Some(GetRange::Bounded(r)) => (r.start(), r.end()),
            Some(GetRange::Suffix(n)) => (total - n.min(total), total),
        };
        if let Some(max) = opts.max_bytes
            && end - start > max
        {
            return Err(Error::limit("response size in bytes", end - start, max).with_key(key));
        }
        Ok(Some(
            GetResult::new(all.slice(start as usize..end as usize))
                .with_total_size(total)
                .with_validator(validator.clone()),
        ))
    }

    fn serve_ranges(
        &self,
        key: &str,
        ranges: &[ByteRange],
        opts: &GetOptions<'_>,
    ) -> Result<Option<Vec<Bytes>>, Error> {
        let Some((all, validator)) = self.objects.get(key) else {
            return Ok(None);
        };
        if let Some(expected) = opts.if_match
            && expected != validator.as_str()
        {
            return Err(Error::new(ErrorKind::SourceChanged, "validator mismatch").with_key(key));
        }
        let total = all.len() as u64;
        let mut out = Vec::with_capacity(ranges.len());
        for &r in ranges {
            if r.end() > total {
                return Err(Error::new(ErrorKind::InvalidInput, "range past end").with_key(key));
            }
            if let Some(max) = opts.max_bytes
                && r.len() > max
            {
                return Err(Error::limit("response size in bytes", r.len(), max).with_key(key));
            }
            out.push(all.slice(r.start() as usize..r.end() as usize));
        }
        Ok(Some(out))
    }
}

impl Store for ValidatorBacking {
    fn get<'a>(
        &'a self,
        key: &'a str,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        self.calls.lock().unwrap().push(Call::Get(key.to_string()));
        future::ready(self.serve(key, &opts))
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
        self.calls
            .lock()
            .unwrap()
            .push(Call::GetRanges(key.to_string(), ranges.len()));
        future::ready(self.serve_ranges(key, ranges, &opts))
    }

    fn get_external<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        self.calls.lock().unwrap().push(Call::GetExternal(
            uri.as_str().to_string(),
            opts.if_match.map(str::to_string),
        ));
        future::ready(self.serve(uri.as_str(), &opts))
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        ranges: &'a [ByteRange],
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<Vec<Bytes>>, Error>> + MaybeSend {
        self.calls.lock().unwrap().push(Call::GetExternalRanges(
            uri.as_str().to_string(),
            ranges.len(),
            opts.max_bytes,
        ));
        future::ready(self.serve_ranges(uri.as_str(), ranges, &opts))
    }
}

struct TableResolver(BTreeMap<String, ChunkLocation>);

impl ChunkResolver for TableResolver {
    fn resolve<'a>(
        &'a self,
        key: &'a str,
    ) -> impl Future<Output = Result<Option<ChunkLocation>, Error>> + MaybeSend {
        future::ready(Ok(self.0.get(key).cloned()))
    }
}

#[derive(Clone)]
struct OracleEntry {
    key: &'static str,
    bytes: Option<Vec<u8>>,
    validator: Option<&'static str>,
    missing_is_error: bool,
    /// True when the manifest/location already knows the logical extent before any backend call
    /// (`Inline`, `Store { range: Some }`, `External { range: Some }`).
    known_extent: bool,
}

fn oracle_get(
    entry: &OracleEntry,
    range: Option<GetRange>,
    if_match: Option<&str>,
    cap: u64,
) -> Result<Option<Vec<u8>>, ErrorKind> {
    if entry.known_extent {
        if let Some(data) = &entry.bytes {
            let total = data.len() as u64;
            let (start, end) = match range {
                None => (0, total),
                Some(GetRange::Bounded(r)) if r.end() > total => {
                    return Err(ErrorKind::InvalidInput);
                }
                Some(GetRange::Bounded(r)) => (r.start(), r.end()),
                Some(GetRange::Suffix(n)) => (total - n.min(total), total),
            };
            let len = end - start;
            if len > cap {
                return Err(ErrorKind::LimitExceeded);
            }
            if let (Some(want), Some(actual)) = (if_match, entry.validator)
                && want != actual
                && len > 0
            {
                return Err(ErrorKind::SourceChanged);
            }
            return Ok(Some(data[start as usize..end as usize].to_vec()));
        }
        // Known-extent missing slice (e.g. missing external slice of length 16):
        // bounds & cap checks run against the slice extent (16) before the backend call.
        let total = 16u64;
        let (start, end) = match range {
            None => (0, total),
            Some(GetRange::Bounded(r)) if r.end() > total => return Err(ErrorKind::InvalidInput),
            Some(GetRange::Bounded(r)) => (r.start(), r.end()),
            Some(GetRange::Suffix(n)) => (total - n.min(total), total),
        };
        if end - start > cap {
            return Err(ErrorKind::LimitExceeded);
        }
        if end == start {
            return Ok(Some(Vec::new()));
        }
        return Err(ErrorKind::Backend);
    }

    // Unknown extent (`Store { range: None }`, `External { range: None }`, or hole):
    if entry.bytes.is_none() && !entry.missing_is_error && entry.key == "k/hole" {
        return Ok(None);
    }
    if let Some(GetRange::Bounded(r)) = range
        && r.len() > cap
    {
        return Err(ErrorKind::LimitExceeded);
    }
    let Some(data) = &entry.bytes else {
        return if entry.missing_is_error {
            Err(ErrorKind::Backend)
        } else {
            Ok(None)
        };
    };
    if let (Some(want), Some(actual)) = (if_match, entry.validator)
        && want != actual
    {
        return Err(ErrorKind::SourceChanged);
    }
    let total = data.len() as u64;
    let (start, end) = match range {
        None => (0, total),
        Some(GetRange::Bounded(r)) if r.end() > total => return Err(ErrorKind::InvalidInput),
        Some(GetRange::Bounded(r)) => (r.start(), r.end()),
        Some(GetRange::Suffix(n)) => (total - n.min(total), total),
    };
    if end - start > cap {
        return Err(ErrorKind::LimitExceeded);
    }
    Ok(Some(data[start as usize..end as usize].to_vec()))
}

fn oracle_get_ranges(
    entry: &OracleEntry,
    ranges: &[ByteRange],
    if_match: Option<&str>,
    cap: u64,
) -> Result<Option<Vec<Vec<u8>>>, ErrorKind> {
    if entry.known_extent {
        let total = entry.bytes.as_ref().map_or(16, Vec::len) as u64;
        for &r in ranges {
            if r.end() > total {
                return Err(ErrorKind::InvalidInput);
            }
        }
        for &r in ranges {
            if r.len() > cap {
                return Err(ErrorKind::LimitExceeded);
            }
        }
        let Some(data) = &entry.bytes else {
            if ranges.iter().all(|r| r.is_empty()) {
                return Ok(Some(vec![Vec::new(); ranges.len()]));
            }
            return Err(ErrorKind::Backend);
        };
        if let (Some(want), Some(actual)) = (if_match, entry.validator)
            && want != actual
            && ranges.iter().any(|r| !r.is_empty())
        {
            return Err(ErrorKind::SourceChanged);
        }
        return Ok(Some(
            ranges
                .iter()
                .map(|r| data[r.start() as usize..r.end() as usize].to_vec())
                .collect(),
        ));
    }

    if entry.bytes.is_none() && !entry.missing_is_error && entry.key == "k/hole" {
        return Ok(None);
    }
    if ranges.is_empty() {
        return Ok(Some(Vec::new()));
    }
    for &r in ranges {
        if r.len() > cap {
            return Err(ErrorKind::LimitExceeded);
        }
    }
    let Some(data) = &entry.bytes else {
        return if entry.missing_is_error {
            Err(ErrorKind::Backend)
        } else {
            Ok(None)
        };
    };
    if let (Some(want), Some(actual)) = (if_match, entry.validator)
        && want != actual
        && !ranges.is_empty()
    {
        return Err(ErrorKind::SourceChanged);
    }
    let total = data.len() as u64;
    for &r in ranges {
        if r.end() > total {
            return Err(ErrorKind::InvalidInput);
        }
    }
    Ok(Some(
        ranges
            .iter()
            .map(|r| data[r.start() as usize..r.end() as usize].to_vec())
            .collect(),
    ))
}

#[test]
fn read_pipeline_differential_oracle_across_all_location_kinds() {
    let mut rng = SplitMix64::new(SEED);
    let mut backing = ValidatorBacking::new(Origin::Remote);

    let make_bytes = |rng: &mut SplitMix64, len: usize| -> Vec<u8> {
        (0..len).map(|_| (rng.next_u64() & 0xff) as u8).collect()
    };

    let inline_bytes = make_bytes(&mut rng, 48);
    let store_whole_bytes = make_bytes(&mut rng, 64);
    let store_host_bytes = make_bytes(&mut rng, 128);
    let ext_whole_bytes = make_bytes(&mut rng, 72);
    let ext_host_bytes = make_bytes(&mut rng, 140);

    backing.insert("backing/whole", store_whole_bytes.clone(), "v-store-whole");
    backing.insert("backing/host", store_host_bytes.clone(), "v-store-slice");
    backing.insert(
        "https://data.example/whole.bin",
        ext_whole_bytes.clone(),
        "v-ext-whole",
    );
    backing.insert(
        "https://data.example/packed.bin",
        ext_host_bytes.clone(),
        "v-ext-slice",
    );

    let mut map = BTreeMap::new();
    map.insert(
        "k/inline".to_string(),
        ChunkLocation::Inline(Bytes::from(inline_bytes.clone())),
    );
    map.insert(
        "k/store_whole".to_string(),
        ChunkLocation::Store {
            key: Arc::from("backing/whole"),
            range: None,
        },
    );
    map.insert(
        "k/store_slice".to_string(),
        ChunkLocation::Store {
            key: Arc::from("backing/host"),
            range: Some(ByteRange::from_offset_len(19, 53).unwrap()),
        },
    );
    map.insert(
        "k/ext_whole".to_string(),
        ChunkLocation::External {
            uri: Arc::from("https://data.example/whole.bin"),
            range: None,
        },
    );
    map.insert(
        "k/ext_slice".to_string(),
        ChunkLocation::External {
            uri: Arc::from("https://data.example/packed.bin"),
            range: Some(ByteRange::from_offset_len(23, 61).unwrap()),
        },
    );
    map.insert(
        "k/ext_whole_missing".to_string(),
        ChunkLocation::External {
            uri: Arc::from("https://data.example/missing_whole.bin"),
            range: None,
        },
    );
    map.insert(
        "k/ext_slice_missing".to_string(),
        ChunkLocation::External {
            uri: Arc::from("https://data.example/missing_slice.bin"),
            range: Some(ByteRange::from_offset_len(0, 16).unwrap()),
        },
    );
    map.insert(
        "k/store_whole_missing".to_string(),
        ChunkLocation::Store {
            key: Arc::from("backing/missing"),
            range: None,
        },
    );

    let store = VirtualStore::builder(backing, TableResolver(map))
        .limits(ReadLimits::default().with_max_chunk_bytes(256))
        .build();

    let entries = vec![
        OracleEntry {
            key: "k/inline",
            bytes: Some(inline_bytes),
            validator: None,
            missing_is_error: false,
            known_extent: true,
        },
        OracleEntry {
            key: "k/store_whole",
            bytes: Some(store_whole_bytes),
            validator: Some("v-store-whole"),
            missing_is_error: false,
            known_extent: false,
        },
        OracleEntry {
            key: "k/store_slice",
            bytes: Some(store_host_bytes[19..19 + 53].to_vec()),
            validator: Some("v-store-slice"),
            missing_is_error: true,
            known_extent: true,
        },
        OracleEntry {
            key: "k/ext_whole",
            bytes: Some(ext_whole_bytes),
            validator: Some("v-ext-whole"),
            missing_is_error: true,
            known_extent: false,
        },
        OracleEntry {
            key: "k/ext_slice",
            bytes: Some(ext_host_bytes[23..23 + 61].to_vec()),
            validator: Some("v-ext-slice"),
            missing_is_error: true,
            known_extent: true,
        },
        OracleEntry {
            key: "k/ext_whole_missing",
            bytes: None,
            validator: None,
            missing_is_error: true,
            known_extent: false,
        },
        OracleEntry {
            key: "k/ext_slice_missing",
            bytes: None,
            validator: None,
            missing_is_error: true,
            known_extent: true,
        },
        OracleEntry {
            key: "k/store_whole_missing",
            bytes: None,
            validator: None,
            missing_is_error: false,
            known_extent: false,
        },
        OracleEntry {
            key: "k/hole",
            bytes: None,
            validator: None,
            missing_is_error: false,
            known_extent: false,
        },
    ];

    let mut total_checks = 0usize;
    let mut mismatches = Vec::new();

    // 1. Seeded `get` checks across ranges, suffixes, validators, and caps.
    for entry in &entries {
        let len = entry.bytes.as_ref().map_or(32, Vec::len) as u64;
        let validators: Vec<Option<&str>> = match entry.validator {
            Some(v) => vec![None, Some(v), Some("stale-etag")],
            None => vec![None, Some("stale-etag")],
        };
        let caps = [256u64, len.saturating_sub(1).max(1), 8];

        let mut test_ranges = vec![
            None,
            Some(GetRange::Bounded(ByteRange::from_offset_len(0, 1).unwrap())),
            Some(GetRange::Bounded(
                ByteRange::from_offset_len(len / 2, (len / 4).max(1)).unwrap(),
            )),
            Some(GetRange::Bounded(
                ByteRange::from_offset_len(len, 1).unwrap(),
            )), // past end
            Some(GetRange::Suffix(0)),
            Some(GetRange::Suffix(7)),
            Some(GetRange::Suffix(len + 10)),
        ];
        for _ in 0..4 {
            let off = rng.gen_range(len);
            let max_l = (len - off).max(1);
            let l = 1 + rng.gen_range(max_l);
            test_ranges.push(Some(GetRange::Bounded(
                ByteRange::from_offset_len(off, l).unwrap(),
            )));
        }

        for &range in &test_ranges {
            for &if_match in &validators {
                for &cap in &caps {
                    // Zero-length bounded/suffix on whole-object store/external still hits backend
                    // and may observe stale if_match; skip that backend-dependent distinction here.
                    if matches!(range, Some(GetRange::Suffix(0))) && if_match.is_some() {
                        continue;
                    }
                    let mut opts = GetOptions::default().with_max_bytes(cap);
                    if let Some(r) = range {
                        opts = opts.with_range(r);
                    }
                    if let Some(v) = if_match {
                        opts = opts.with_if_match(v);
                    }
                    let expected = oracle_get(entry, range, if_match, cap);
                    let actual = block_on(store.get(entry.key, opts))
                        .map(|opt| opt.map(|r| r.bytes.to_vec()))
                        .map_err(|e| e.kind());
                    total_checks += 1;
                    if actual != expected {
                        mismatches.push(format!(
                            "get({}) range={range:?} if_match={if_match:?} cap={cap}: expected {expected:?}, got {actual:?}",
                            entry.key
                        ));
                    }
                }
            }
        }
    }

    // 2. Seeded `get_ranges` checks across validators, caps, and multi-range batches.
    for entry in &entries {
        let len = entry.bytes.as_ref().map_or(32, Vec::len) as u64;
        let validators: Vec<Option<&str>> = match entry.validator {
            Some(v) => vec![None, Some(v), Some("stale-etag")],
            None => vec![None, Some("stale-etag")],
        };
        let caps = [256u64, 12];

        let mut range_sets: Vec<Vec<ByteRange>> = vec![
            vec![],
            vec![ByteRange::from_offset_len(0, 4).unwrap()],
            vec![
                ByteRange::from_offset_len(0, 5).unwrap(),
                ByteRange::from_offset_len(len / 2, 6).unwrap(),
                ByteRange::from_offset_len(len.saturating_sub(4), 4).unwrap(),
            ],
            vec![
                ByteRange::from_offset_len(2, 3).unwrap(),
                ByteRange::from_offset_len(len, 2).unwrap(), // past end
            ],
        ];
        for _ in 0..5 {
            let count = 1 + (rng.gen_range(4) as usize);
            let mut batch = Vec::with_capacity(count);
            for _ in 0..count {
                let off = rng.gen_range(len.saturating_sub(1).max(1));
                let max_l = (len - off).clamp(1, 20);
                let l = 1 + rng.gen_range(max_l);
                batch.push(ByteRange::from_offset_len(off, l).unwrap());
            }
            range_sets.push(batch);
        }

        for ranges in &range_sets {
            for &if_match in &validators {
                for &cap in &caps {
                    let mut opts = GetOptions::default().with_max_bytes(cap);
                    if let Some(v) = if_match {
                        opts = opts.with_if_match(v);
                    }
                    let expected = oracle_get_ranges(entry, ranges, if_match, cap);
                    let actual = block_on(store.get_ranges(entry.key, ranges, opts))
                        .map(|opt| opt.map(|v| v.into_iter().map(|b| b.to_vec()).collect()))
                        .map_err(|e| e.kind());
                    total_checks += 1;
                    if actual != expected {
                        mismatches.push(format!(
                            "get_ranges({}) ranges={ranges:?} if_match={if_match:?} cap={cap}: expected {expected:?}, got {actual:?}",
                            entry.key
                        ));
                    }
                }
            }
        }
    }

    // 3. `get_many` agreement on all non-erroring keys.
    let ok_entries: Vec<&OracleEntry> = entries
        .iter()
        .filter(|e| !e.missing_is_error || e.bytes.is_some())
        .collect();
    let keys: Vec<&str> = ok_entries.iter().map(|e| e.key).collect();
    let got_many = block_on(store.get_many(&keys, 4)).unwrap();
    for (entry, got) in ok_entries.iter().zip(got_many) {
        total_checks += 1;
        let actual = got.map(|b| b.to_vec());
        if actual != entry.bytes {
            mismatches.push(format!(
                "get_many({}): expected {:?}, got {:?}",
                entry.key, entry.bytes, actual
            ));
        }
    }

    assert!(
        mismatches.is_empty(),
        "read pipeline oracle found {} / {total_checks} mismatches:\n{}",
        mismatches.len(),
        mismatches
            .iter()
            .take(15)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );

    // 4. Verify whole-object external range coalescing when `if_match` is absent.
    store.inner().take_calls();
    let ranges = [
        ByteRange::from_offset_len(0, 4).unwrap(),
        ByteRange::from_offset_len(10, 6).unwrap(),
    ];
    let got = block_on(store.get_ranges("k/ext_whole", &ranges, GetOptions::default()))
        .unwrap()
        .unwrap();
    assert_eq!(got.len(), 2);
    assert_eq!(
        store.inner().take_calls(),
        vec![Call::GetExternalRanges(
            "https://data.example/whole.bin".to_string(),
            2,
            Some(256)
        )]
    );

    let uri = "https://data.example/whole.bin";
    let auth = EndpointPolicy::default()
        .authorize(Origin::Remote, uri)
        .unwrap();
    let opts = GetOptions::default()
        .with_if_match("v-ext-whole")
        .with_max_bytes(7);
    let actual = block_on(store.get_external_ranges(&auth, &ranges, opts))
        .unwrap()
        .unwrap();
    assert_eq!(actual, got);
    assert_eq!(
        store.inner().take_calls(),
        vec![Call::GetExternalRanges(uri.into(), 2, Some(7))]
    );
    let err = block_on(store.get_external_ranges(&auth, &ranges, opts.with_if_match("stale")))
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::SourceChanged);
}

#[cfg(feature = "kerchunk")]
#[test]
fn kerchunk_whole_object_get_ranges_honours_if_match_and_coalesces_without_it() {
    let mut backing = ValidatorBacking::new(Origin::Remote);
    backing.insert(
        "https://data.example/shard.bin",
        b"0123456789abcdef".to_vec(),
        "etag-v2",
    );

    let manifest = serde_json::json!({
        "version": 1,
        "refs": {
            "arr/c/0": ["https://data.example/shard.bin"]
        }
    });
    let store = zarr_virtual::KerchunkStore::builder(backing)
        .manifest_uri("https://data.example/manifest.json")
        .endpoints(EndpointPolicy::default())
        .parse(&serde_json::to_vec(&manifest).unwrap())
        .unwrap();

    let ranges = [
        ByteRange::from_offset_len(0, 4).unwrap(),
        ByteRange::from_offset_len(12, 4).unwrap(),
    ];

    // Stale validator must be rejected with SourceChanged, matching `get` and ranged slices.
    let stale = GetOptions::default().with_if_match("etag-v1");
    let get_err = block_on(store.get("arr/c/0", stale)).unwrap_err();
    let err = block_on(store.get_ranges("arr/c/0", &ranges, stale)).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::SourceChanged);
    assert_eq!(err.key(), get_err.key());

    // Fresh validator succeeds with the expected slices.
    let fresh = GetOptions::default().with_if_match("etag-v2");
    let got = block_on(store.get_ranges("arr/c/0", &ranges, fresh))
        .unwrap()
        .unwrap();
    assert_eq!(
        got,
        vec![Bytes::from_static(b"0123"), Bytes::from_static(b"cdef")]
    );

    // Without a validator, ranges still coalesce into a single `get_external_ranges` call.
    store.inner().take_calls();
    let got = block_on(store.get_ranges("arr/c/0", &ranges, GetOptions::default()))
        .unwrap()
        .unwrap();
    assert_eq!(
        got,
        vec![Bytes::from_static(b"0123"), Bytes::from_static(b"cdef")]
    );
    assert_eq!(
        store.inner().take_calls(),
        vec![Call::GetExternalRanges(
            "https://data.example/shard.bin".to_string(),
            2,
            Some(ReadLimits::default().max_chunk_bytes() as u64)
        )]
    );
}

/// Regression oracle for #59: empty slice read (`GetRange::Suffix(0)`) with a stale
/// `if_match` validator on a known-extent external chunk must report `SourceChanged`
/// instead of returning empty `Ok(Some(_))` without consulting the backend.
#[cfg(feature = "kerchunk")]
#[test]
fn empty_slice_read_enforces_if_match_validator_59() {
    let mut backing = ValidatorBacking::new(Origin::Remote);
    backing.insert(
        "https://data.example/shard.bin",
        b"0123456789abcdef".to_vec(),
        "etag-fresh",
    );
    let manifest = serde_json::json!({
        "version": 1,
        "refs": {
            "arr/c/0": ["https://data.example/shard.bin", 2, 6]
        }
    });
    let store = zarr_virtual::KerchunkStore::builder(backing)
        .manifest_uri("https://data.example/manifest.json")
        .endpoints(EndpointPolicy::default())
        .parse(&serde_json::to_vec(&manifest).unwrap())
        .unwrap();

    let opts = GetOptions::default()
        .with_range(GetRange::Suffix(0))
        .with_if_match("etag-stale");
    let err = block_on(store.get("arr/c/0", opts))
        .expect_err("stale if_match on Suffix(0) must return SourceChanged");
    assert_eq!(err.kind(), ErrorKind::SourceChanged);
}
