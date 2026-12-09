//! `icechunk_snapshot(objects, ref, budgets)`
//!
//! Builds an Icechunk repository from fuzzed arrays / manifests / chunk refs (v1 and v2
//! envelopes, compressed or not, FlatBuffer vectors of every chunk kind), optionally corrupts or
//! drops objects, opens it through a fuzzed ref under fuzzed budgets (including `usize::MAX`), and
//! reads chunks back from an in-memory, network-free store.
//!
//! Invariants:
//! - No panics or arithmetic overflow for any object bytes or budget.
//! - Successful chunk reads never exceed `max_chunk_bytes` and, for uncorrupted repositories,
//!   equal the bytes of one of the chunk refs declared for that coordinate (inline payload, or the
//!   slice of the backing `chunks/<id>` / external object).
//! - Single `get` and batched `fetch_chunk_payloads` agree.
//! - Every external (non-repository) backend read is authorized by the store's endpoint policy.
#![no_main]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use arbitrary::Arbitrary;
use futures_executor::block_on;
use libfuzzer_sys::fuzz_target;
use zarr_virtual::fixture::{
    IcechunkArraySpec, IcechunkTestChunk, build_icechunk_manifest, build_icechunk_repo_v2,
    build_icechunk_snapshot, wrap_icechunk_binary,
};
use zarr_virtual::icechunk::{encode_crockford, unwrap_icechunk_file};
use zarr_virtual::store::{BoxFuture, ZarrStore};
use zarr_virtual::{
    IcechunkRef, IcechunkStore, VirtualStoreConfig, VirtualStoreError, fetch_chunk_payloads,
};

const FILE_TYPE_SNAPSHOT: u8 = 1;
const FILE_TYPE_MANIFEST: u8 = 2;
const FILE_TYPE_REPO: u8 = 6;
const SPEC_VERSION_AT: usize = 12 + 24;

const PATHS: &[&str] = &["/a", "/b", "/g/c", "/"];
const VIRTUAL_URIS: &[&str] = &[
    "https://cdn.example/v.bin",
    "https://cdn.example/missing.bin",
    "s3://bucket/v.bin",
    "https://other.example/v.bin",
    "/etc/passwd",
    "file:///etc/passwd",
    "http://127.0.0.1/v",
    "http://169.254.169.254/latest",
];
const MANIFEST_CAPS: &[usize] = &[0, 64, 4096, 1 << 20, usize::MAX];
const CHUNK_CAPS: &[usize] = &[0, 3, 64, 4096, usize::MAX];

/// `(array path without leading slash, coords)` -> acceptable payloads (`None`: unreadable).
type Expected = HashMap<(String, Vec<u32>), Vec<Option<Vec<u8>>>>;

fn pick<T: Copy>(table: &[T], i: u8) -> T {
    table[usize::from(i) % table.len()]
}

#[derive(Arbitrary, Debug)]
enum ChunkKind {
    Inline(Vec<u8>),
    Native { cid: u8, off: u16, len: u16 },
    NativeHuge { cid: u8, off: u64, len: u64 },
    Virtual { uri: u8, off: u16, len: u16 },
}

#[derive(Arbitrary, Debug)]
struct ChunkSpec {
    coords: Vec<u8>,
    kind: ChunkKind,
}

#[derive(Arbitrary, Debug)]
struct ManifestSpec {
    id: u8,
    extents: Vec<(u8, u8)>,
    chunks: Vec<ChunkSpec>,
    present: bool,
    compressed: bool,
    v2_envelope: bool,
}

#[derive(Arbitrary, Debug)]
struct ArraySpec {
    path: u8,
    dims: Vec<(u16, u8)>,
    manifests: Vec<ManifestSpec>,
}

#[derive(Arbitrary, Debug)]
enum RefSpec {
    Snapshot,
    WrongSnapshotId,
    BranchRefJson,
    TagRefJson,
    DefaultViaRepo,
    RawSnapshot(Vec<u8>),
}

#[derive(Arbitrary, Debug)]
struct Mutation {
    object: u8,
    at: u16,
    byte: u8,
    truncate: bool,
}

#[derive(Arbitrary, Debug)]
struct Input {
    arrays: Vec<ArraySpec>,
    snapshot_compressed: bool,
    snapshot_v2: bool,
    reference: RefSpec,
    vcc: Option<u8>,
    remote: bool,
    max_manifest: u8,
    max_chunk: u8,
    max_cached: u8,
    allowlist: Option<u8>,
    mutations: Vec<Mutation>,
    reads: Vec<(u8, Vec<u8>)>,
}

/// Backing object store: repository files, native chunk objects and external objects.
#[derive(Debug, Default)]
struct Objects {
    map: HashMap<String, Vec<u8>>,
    remote: bool,
    reads: Mutex<Vec<String>>,
}

impl ZarrStore for Objects {
    fn get<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
        self.reads.lock().unwrap().push(key.to_string());
        let out = self.map.get(key).cloned();
        Box::pin(async move { Ok(out) })
    }

    fn is_remote_store(&self) -> bool {
        self.remote
    }
}

fn native_blob(cid: u8) -> Vec<u8> {
    (0..300u16)
        .map(|i| (i as u8).wrapping_mul(cid | 1))
        .collect()
}

fn external_blob(uri: &str) -> Vec<u8> {
    uri.bytes().cycle().take(500).collect()
}

/// Re-envelope a fixture file: choose compression and the spec-version byte.
fn envelope(file: Vec<u8>, file_type: u8, compressed: bool, v2: bool) -> Vec<u8> {
    let mut out = if compressed {
        file
    } else {
        let (_, payload) = unwrap_icechunk_file(&file, file_type, usize::MAX).unwrap();
        wrap_icechunk_binary(file_type, false, &payload)
    };
    if v2 {
        out[SPEC_VERSION_AT] = 2;
    }
    out
}

/// Expected bytes of `[off, off + len)`. An empty range is empty bytes regardless of `off`: zero-
/// length reads never touch the backend.
fn slice(blob: &[u8], off: u64, len: u64) -> Option<Vec<u8>> {
    if len == 0 {
        return Some(Vec::new());
    }
    let end = off.checked_add(len)?;
    (end <= blob.len() as u64).then(|| blob[off as usize..end as usize].to_vec())
}

fn run(input: Input) {
    let mut objects = Objects {
        remote: input.remote,
        ..Default::default()
    };
    let mut expected: Expected = HashMap::new();
    let mut specs = Vec::new();
    let mut array_paths = Vec::new();

    for (ai, arr) in input.arrays.iter().take(3).enumerate() {
        let node_id = [ai as u8 + 1; 8];
        let path = pick(PATHS, arr.path).to_string();
        let shape: Vec<(u64, u32)> = arr
            .dims
            .iter()
            .take(3)
            .map(|&(len, n)| (u64::from(len), u32::from(n)))
            .collect();
        let norm = path.trim_matches('/').to_string();
        let mut mrefs = Vec::new();
        for m in arr.manifests.iter().take(3) {
            let mid = [m.id; 12];
            let chunks: Vec<IcechunkTestChunk> = m
                .chunks
                .iter()
                .take(8)
                .map(|c| {
                    let coords: Vec<u32> = c.coords.iter().take(3).map(|&x| u32::from(x)).collect();
                    let (chunk, payload) = match &c.kind {
                        ChunkKind::Inline(b) => (
                            IcechunkTestChunk::Inline(coords.clone(), b.clone()),
                            Some(b.clone()),
                        ),
                        ChunkKind::Native { cid, off, len } => {
                            let (o, l) = (u64::from(*off), u64::from(*len));
                            (
                                IcechunkTestChunk::Native(coords.clone(), [*cid; 12], o, l),
                                slice(&native_blob(*cid), o, l),
                            )
                        }
                        ChunkKind::NativeHuge { cid, off, len } => (
                            IcechunkTestChunk::Native(coords.clone(), [*cid; 12], *off, *len),
                            slice(&native_blob(*cid), *off, *len),
                        ),
                        ChunkKind::Virtual { uri, off, len } => {
                            let u = pick(VIRTUAL_URIS, *uri);
                            let (o, l) = (u64::from(*off), u64::from(*len));
                            (
                                IcechunkTestChunk::Virtual(coords.clone(), u.to_string(), o, l),
                                slice(&external_blob(u), o, l),
                            )
                        }
                    };
                    expected
                        .entry((norm.clone(), coords))
                        .or_default()
                        .push(payload);
                    chunk
                })
                .collect();
            if m.present {
                let raw = build_icechunk_manifest(mid, &[(node_id, &chunks)]);
                objects.map.insert(
                    format!("manifests/{}", encode_crockford(&mid)),
                    envelope(raw, FILE_TYPE_MANIFEST, m.compressed, m.v2_envelope),
                );
            }
            let extents = m
                .extents
                .iter()
                .take(3)
                .map(|&(a, b)| (u32::from(a), u32::from(b)))
                .collect();
            mrefs.push((mid, extents));
        }
        array_paths.push(norm);
        specs.push(IcechunkArraySpec {
            node_id,
            path,
            zarr_json: br#"{"data_type":"uint8","fill_value":0,"codecs":[{"name":"bytes"}]}"#
                .to_vec(),
            dim_names: (0..shape.len()).map(|i| format!("d{i}")).collect(),
            shape,
            manifests: mrefs,
        });
    }

    for cid in 0..=255u8 {
        objects.map.insert(
            format!("chunks/{}", encode_crockford(&[cid; 12])),
            native_blob(cid),
        );
    }
    for u in VIRTUAL_URIS {
        if !u.contains("missing") {
            objects.map.insert((*u).to_string(), external_blob(u));
        }
    }

    let snap = [0x5a; 12];
    let snap_id = encode_crockford(&snap);
    let snapshot = envelope(
        build_icechunk_snapshot(snap, br#"{"attributes":{}}"#, &specs),
        FILE_TYPE_SNAPSHOT,
        input.snapshot_compressed,
        input.snapshot_v2,
    );
    objects.map.insert(format!("snapshots/{snap_id}"), snapshot);
    let ref_json = format!(r#"{{"snapshot":"{snap_id}"}}"#).into_bytes();
    let reference = match &input.reference {
        RefSpec::Snapshot => IcechunkRef::Snapshot(snap_id.clone()),
        RefSpec::WrongSnapshotId => IcechunkRef::Snapshot(encode_crockford(&[1; 12])),
        RefSpec::BranchRefJson => {
            objects
                .map
                .insert("refs/branch.main/ref.json".into(), ref_json);
            IcechunkRef::Branch("main".into())
        }
        RefSpec::TagRefJson => {
            objects.map.insert("refs/tag.v1/ref.json".into(), ref_json);
            IcechunkRef::Tag("v1".into())
        }
        RefSpec::DefaultViaRepo => {
            let repo = build_icechunk_repo_v2(&[snap], &[("main", 0)]);
            objects.map.insert(
                "repo".into(),
                envelope(repo, FILE_TYPE_REPO, true, input.snapshot_v2),
            );
            IcechunkRef::Default
        }
        RefSpec::RawSnapshot(raw) => {
            objects
                .map
                .insert(format!("snapshots/{snap_id}"), raw.clone());
            IcechunkRef::Snapshot(snap_id.clone())
        }
    };
    if let Some(v) = input.vcc {
        let prefix = ["https://cdn.example/", "s3://bucket/", "/"][usize::from(v) % 3];
        objects.map.insert(
            "config.yaml".into(),
            format!("virtual_chunk_containers:\n  - url_prefix: \"{prefix}\"\n").into_bytes(),
        );
    }

    let mut corrupted = matches!(input.reference, RefSpec::RawSnapshot(_));
    if !input.mutations.is_empty() {
        let mut keys: Vec<String> = objects
            .map
            .keys()
            .filter(|k| !k.starts_with("chunks/") && !k.contains("://"))
            .cloned()
            .collect();
        keys.sort();
        for m in input.mutations.iter().take(4) {
            if keys.is_empty() {
                break;
            }
            let key = &keys[usize::from(m.object) % keys.len()];
            let obj = objects.map.get_mut(key).unwrap();
            if obj.is_empty() {
                continue;
            }
            let at = usize::from(m.at) % obj.len();
            if m.truncate {
                obj.truncate(at);
            } else {
                obj[at] ^= m.byte;
            }
            corrupted = true;
        }
    }

    let mut config = VirtualStoreConfig::default()
        .with_max_manifest_bytes(pick(MANIFEST_CAPS, input.max_manifest))
        .with_max_chunk_bytes(pick(CHUNK_CAPS, input.max_chunk))
        .with_max_cached_manifests(usize::from(input.max_cached % 4));
    if let Some(a) = input.allowlist {
        config = config.with_allowed_url_prefixes([pick(
            &["https://cdn.example/", "s3://bucket", "http://127.0.0.1/"],
            a,
        )]);
    }
    let cap = config.max_chunk_bytes;

    let objects = Arc::new(objects);
    let backing: Arc<dyn ZarrStore> = objects.clone();
    let Ok(store) = block_on(IcechunkStore::open_with_config(backing, &reference, config)) else {
        return;
    };
    objects.reads.lock().unwrap().clear();

    for (arr, coords) in input.reads.iter().take(16) {
        if array_paths.is_empty() {
            break;
        }
        let path = &array_paths[usize::from(*arr) % array_paths.len()];
        let coords: Vec<u32> = coords.iter().take(3).map(|&c| u32::from(c)).collect();
        let mut key = if path.is_empty() {
            "c".to_string()
        } else {
            format!("{path}/c")
        };
        for c in &coords {
            key.push_str(&format!("/{c}"));
        }

        let single = block_on(store.get(&key));
        let batch = block_on(fetch_chunk_payloads(
            &*store,
            std::slice::from_ref(&key),
            true,
            2,
        ));
        if let Ok(Some(bytes)) = &single {
            assert!(bytes.len() <= cap, "{} bytes over cap {cap}", bytes.len());
            if !corrupted {
                let candidates = expected.get(&(path.clone(), coords.clone()));
                assert!(
                    candidates.is_some_and(|c| c.iter().flatten().any(|e| e == bytes)),
                    "chunk {key:?} returned bytes matching no declared ref"
                );
            }
            assert_eq!(
                batch.as_ref().ok().map(|v| v[0].as_deref()),
                Some(Some(bytes.as_slice())),
                "batch read of {key:?} disagrees with get"
            );
        }
        if let Ok(out) = &batch {
            out.iter().flatten().for_each(|b| assert!(b.len() <= cap));
        }

        let reads = std::mem::take(&mut *objects.reads.lock().unwrap());
        for r in reads {
            if r.starts_with("manifests/") || r.starts_with("chunks/") {
                continue;
            }
            assert!(
                store.check_external_uri(&r).is_ok(),
                "backend read unauthorized external target {r:?}"
            );
        }
    }
}

fuzz_target!(|input: Input| run(input));
