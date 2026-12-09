//! `kerchunk_policy(manifest, origin, config, operation)`
//!
//! Parses a structured (or raw) Kerchunk v1 manifest under a fuzzed origin and policy, then runs
//! fuzzed read operations against a recording mock store with **zero network access**.
//!
//! Invariants:
//! - Every backend read targets a URI that the store's full endpoint policy authorizes.
//! - Operations refused with `Forbidden` perform zero backend reads.
//! - Every successful read returns at most `max_chunk_bytes`, inline or external.
//! - Single `get`, batched `fetch_chunk_payloads`, `get_range` and `get_ranges_for_key` agree.
#![no_main]

use std::sync::Mutex;

use arbitrary::Arbitrary;
use futures_executor::block_on;
use libfuzzer_sys::fuzz_target;
use zarr_virtual::store::{BoxFuture, ZarrStore};
use zarr_virtual::{KerchunkStore, VirtualStoreConfig, VirtualStoreError, fetch_chunk_payloads};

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
    allowlist: Option<Vec<Text>>,
    deny_private: bool,
    local_roots: Option<Vec<Text>>,
}

#[derive(Arbitrary, Debug)]
enum Op {
    Get(u8),
    Range(u8, u16, u16),
    Batch(Vec<u8>, bool),
    Ranges(u8, Vec<(u16, u16)>),
    Size(u8),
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

/// Deterministic, network-free object content: every key exists except `*missing*`; `*big*`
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

#[derive(Debug, Default)]
struct RecordingStore {
    remote: bool,
    reads: Mutex<Vec<String>>,
}

impl RecordingStore {
    fn take_reads(&self) -> Vec<String> {
        std::mem::take(&mut *self.reads.lock().unwrap())
    }
}

impl ZarrStore for RecordingStore {
    fn get<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
        self.reads.lock().unwrap().push(key.to_string());
        Box::pin(async move { Ok(content(key)) })
    }

    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
        self.reads.lock().unwrap().push(key.to_string());
        Box::pin(async move {
            let Some(all) = content(key) else {
                return Ok(None);
            };
            let (s, e) = (start as usize, end as usize);
            if start > end || end > all.len() as u64 {
                return Err(VirtualStoreError::Io {
                    key: key.to_string(),
                    message: "out of bounds".into(),
                });
            }
            Ok(Some(all[s..e].to_vec()))
        })
    }

    fn is_remote_store(&self) -> bool {
        self.remote
    }
}

fn build_config(c: &ConfigSpec) -> VirtualStoreConfig {
    let cap = |i: u8| CAPS[usize::from(i) % CAPS.len()];
    let mut cfg = VirtualStoreConfig::default()
        .with_max_chunk_bytes(cap(c.max_chunk_bytes))
        .with_max_kerchunk_target_uri_bytes(cap(c.max_target_uri))
        .with_max_kerchunk_expanded_bytes(cap(c.max_expanded))
        .with_max_kerchunk_manifest_bytes(cap(c.max_manifest).max(1 << 16))
        .with_deny_private_network_targets(c.deny_private);
    if let Some(list) = &c.allowlist {
        cfg = cfg.with_allowed_url_prefixes(list.iter().map(|t| t.resolve(PREFIXES)));
    }
    if let Some(list) = &c.local_roots {
        cfg = cfg.with_local_target_roots(list.iter().map(|t| t.resolve(PREFIXES)));
    }
    cfg
}

fn assert_authorized(store: &KerchunkStore<RecordingStore>, reads: &[String]) {
    for key in reads {
        assert!(
            store.check_external_uri(key).is_ok(),
            "backend read an unauthorized target {key:?}"
        );
    }
}

fn check_cap(bytes: &[u8], cap: usize) {
    assert!(
        bytes.len() <= cap,
        "read {} bytes over cap {cap}",
        bytes.len()
    );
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
    let config = build_config(&input.config);
    let cap = config.max_chunk_bytes;
    let backend = RecordingStore {
        remote: input.backend_remote,
        ..Default::default()
    };
    let Ok(store) = KerchunkStore::from_json_bytes_with_config(backend, &origin, &bytes, config)
    else {
        return;
    };
    // Parsing performs no I/O.
    assert!(store.inner().take_reads().is_empty());
    let key_at = |i: u8| keys[usize::from(i) % keys.len()].clone();

    for op in input.ops.iter().take(16) {
        let (forbidden, reads) = match op {
            Op::Get(i) => {
                let key = key_at(*i);
                let res = block_on(store.get(&key));
                let reads = store.inner().take_reads();
                if let Ok(Some(b)) = &res {
                    check_cap(b, cap);
                    check_agreement(&store, &key, b, cap);
                }
                if res.is_err() && keys.contains(&key) && key != ".zmetadata" {
                    let batch = block_on(fetch_chunk_payloads(
                        &store,
                        std::slice::from_ref(&key),
                        true,
                        2,
                    ));
                    assert!(
                        batch.is_err(),
                        "get({key:?}) failed but batch read succeeded"
                    );
                    store.inner().take_reads();
                }
                (matches!(res, Err(VirtualStoreError::Forbidden(_))), reads)
            }
            Op::Range(i, s, e) => {
                let res = block_on(store.get_range(&key_at(*i), u64::from(*s), u64::from(*e)));
                if let Ok(Some(b)) = &res {
                    check_cap(b, cap);
                    assert_eq!(b.len() as u64, u64::from(*e) - u64::from(*s));
                }
                (
                    matches!(res, Err(VirtualStoreError::Forbidden(_))),
                    store.inner().take_reads(),
                )
            }
            Op::Batch(idx, fill) => {
                let ks: Vec<String> = idx.iter().take(16).map(|&i| key_at(i)).collect();
                let res = block_on(fetch_chunk_payloads(&store, &ks, *fill, 4));
                if let Ok(out) = &res {
                    assert_eq!(out.len(), ks.len());
                    out.iter().flatten().for_each(|b| check_cap(b, cap));
                }
                (
                    matches!(res, Err(VirtualStoreError::Forbidden(_))),
                    store.inner().take_reads(),
                )
            }
            Op::Ranges(i, rs) => {
                let rs: Vec<(u64, u64)> = rs
                    .iter()
                    .take(8)
                    .map(|&(o, l)| (u64::from(o), u64::from(l)))
                    .collect();
                let res = block_on(store.get_ranges_for_key(&key_at(*i), &rs));
                if let Ok(out) = &res {
                    assert_eq!(out.len(), rs.len());
                    for (b, &(_, l)) in out.iter().flatten().zip(&rs) {
                        check_cap(b, cap);
                        assert_eq!(b.len() as u64, l);
                    }
                }
                (
                    matches!(res, Err(VirtualStoreError::Forbidden(_))),
                    store.inner().take_reads(),
                )
            }
            Op::Size(i) => {
                let res = block_on(store.size(&key_at(*i)));
                (
                    matches!(res, Err(VirtualStoreError::Forbidden(_))),
                    store.inner().take_reads(),
                )
            }
        };
        assert_authorized(&store, &reads);
        if forbidden {
            assert!(reads.is_empty(), "denied operation read {reads:?}");
        }
    }
}

/// A successful single `get` must agree with batch, full-range and range-list reads.
fn check_agreement(store: &KerchunkStore<RecordingStore>, key: &str, bytes: &[u8], cap: usize) {
    let n = bytes.len() as u64;
    let batch = block_on(fetch_chunk_payloads(store, &[key.to_string()], true, 2));
    if key != ".zmetadata" || store.resolve_target_is_ref(key) {
        assert_eq!(
            batch.as_ref().ok().map(|v| v[0].as_deref()),
            Some(Some(bytes)),
            "batch read of {key:?} disagrees with get: {batch:?}"
        );
    }
    let range = block_on(store.get_range(key, 0, n)).expect("full-range read after get");
    assert_eq!(
        range.as_deref(),
        Some(bytes),
        "get_range(0..len) of {key:?}"
    );
    let ranges = block_on(store.get_ranges_for_key(key, &[(0, n)])).expect("range list");
    assert_eq!(
        ranges[0].as_deref(),
        Some(bytes),
        "get_ranges_for_key of {key:?}"
    );
    if n > 2 {
        let mid = block_on(store.get_range(key, 1, n - 1)).expect("sub-range read");
        assert_eq!(mid.as_deref(), Some(&bytes[1..bytes.len() - 1]));
    }
    check_cap(bytes, cap);
    let reads = store.inner().take_reads();
    assert_authorized(store, &reads);
}

trait RefLookup {
    fn resolve_target_is_ref(&self, key: &str) -> bool;
}

impl RefLookup for KerchunkStore<RecordingStore> {
    fn resolve_target_is_ref(&self, key: &str) -> bool {
        use zarr_virtual::VirtualChunkResolver;
        matches!(block_on(self.resolve_chunk(key)), Ok(Some(_)))
    }
}

fuzz_target!(|input: Input| run(input));
