//! `icechunk_snapshot(objects, ref, budgets)`
//!
//! Builds an Icechunk repository from fuzzed arrays / manifests / chunk refs (v1 and v2
//! envelopes, compressed or not, FlatBuffer vectors of every chunk kind), optionally corrupts or
//! drops objects, opens it through a fuzzed [`IcechunkRef`], `config.yaml` source,
//! [`UndeclaredContainers`] mode, [`EndpointPolicy`] and [`ReadLimits`] (including `usize::MAX`),
//! and reads chunks back from an in-memory, network-free [`Store`].
//!
//! Invariants:
//! - No panics or arithmetic overflow for any object bytes or budget.
//! - The pinned snapshot is the only one in the repository; a valid but unknown `SnapshotId`
//!   never opens; a flow-style non-empty `virtual_chunk_containers` never opens (fails closed).
//! - Successful chunk reads never exceed `max_chunk_bytes` and, for uncorrupted repositories,
//!   equal the bytes of one of the chunk refs declared for that coordinate (inline payload, or the
//!   slice of the backing `chunks/<id>` / external object) that the store may serve (virtual refs
//!   must pass the endpoint policy and the declared containers).
//! - Single `get` and batched `get_many` agree (single-key batches on result and failure kind;
//!   a multi-key batch on every key).
//! - Every external backend read (`get_external`) is authorized by the store's endpoint policy
//!   for the backing origin and lies in a declared virtual chunk container (or containers are
//!   undeclared under `UndeclaredContainers::EndpointPolicyOnly`). After opening, the repository
//!   key space is only read under `manifests/` and `chunks/`.
//! - Reads refused with `Forbidden` perform zero external reads; a batch containing a forbidden
//!   key fails with zero external reads.
#![no_main]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use arbitrary::Arbitrary;
use futures_executor::block_on;
use libfuzzer_sys::fuzz_target;
use std::future::{self, Future};
use zarr_virtual::fixture::{
    IcechunkArraySpec, IcechunkTestChunk, MANIFEST_FILE_TYPE, REPO_FILE_TYPE, SNAPSHOT_FILE_TYPE,
    build_icechunk_manifest, build_icechunk_repo_v2, build_icechunk_snapshot, encode_crockford,
    unwrap_icechunk_file, wrap_icechunk_binary,
};
use zarr_virtual::{
    AuthorizedUri, ByteRange, Bytes, ConfigYaml, EndpointPolicy, Error, ErrorKind, GetOptions,
    GetRange, GetResult, IcechunkRef, IcechunkStore, LocalTargets, MaybeSend, Origin, ReadLimits,
    RefName, RemoteTargets, SnapshotId, Store, UndeclaredContainers, UrlPrefix,
};

/// Offset of the spec-version byte in the envelope: 12-byte magic + 24-byte implementation name.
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
const ALLOWLISTS: &[&str] = &["https://cdn.example/", "s3://bucket", "http://127.0.0.1/"];
/// `config.yaml` bodies selected by `Input::vcc`.
const CONFIGS: &[&str] = &[
    "virtual_chunk_containers:\n  - url_prefix: \"https://cdn.example/\"\n",
    "virtual_chunk_containers:\n  - url_prefix: \"s3://bucket/\"\n",
    "virtual_chunk_containers:\n  - url_prefix: \"/\"\n",
    "virtual_chunk_containers: []\n",
    "virtual_chunk_containers: [{url_prefix: \"https://cdn.example/\"}]\n",
];

/// What the harness expects `config.yaml` to declare.
#[derive(Debug, Clone)]
enum Containers {
    Undeclared,
    Declared(Vec<&'static str>),
    /// Flow-style non-empty: the store must refuse to open.
    Unreadable,
}

fn containers_of(vcc: u8) -> Containers {
    match usize::from(vcc) % CONFIGS.len() {
        0 => Containers::Declared(vec!["https://cdn.example/"]),
        1 => Containers::Declared(vec!["s3://bucket/"]),
        2 => Containers::Declared(vec!["/"]),
        3 => Containers::Declared(Vec::new()),
        _ => Containers::Unreadable,
    }
}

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
    /// `IcechunkRef::Snapshot` of the repository's snapshot.
    Snapshot,
    /// A valid `SnapshotId` the repository does not contain.
    WrongSnapshotId,
    /// `IcechunkRef::main()` via `refs/branch.main/ref.json`.
    BranchRefJson,
    /// `tag:v1` via `refs/tag.v1/ref.json`.
    TagRefJson,
    /// `IcechunkRef::main()` resolved through the v2 `repo` object.
    DefaultViaRepo,
    /// The snapshot object replaced by raw bytes.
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
    /// `config.yaml` body from `CONFIGS`; `None`: no `config.yaml`.
    vcc: Option<u8>,
    /// Bit 0: remote backing origin. Bit 1: `UndeclaredContainers::EndpointPolicyOnly`.
    /// Bit 2: the backing store can list (`list_dir`). Bits 3-4: `LocalTargets` mode.
    /// Bits 5-6: `ConfigYaml` source (`Fetch`, `Bytes`, `Absent`). Bit 7: without an
    /// allowlist, `RemoteTargets::Unrestricted` instead of `PublicOnly`.
    flags: u8,
    max_manifest: u8,
    max_chunk: u8,
    max_cached: u8,
    /// `RemoteTargets::Prefixes` with one prefix from `ALLOWLISTS`.
    allowlist: Option<u8>,
    mutations: Vec<Mutation>,
    reads: Vec<(u8, Vec<u8>)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Call {
    Get(String),
    External(String),
}

/// Backing object store: repository files and native chunk objects in `map`, external (virtual
/// chunk) objects in `external`, served only through `get_external`.
#[derive(Debug)]
struct Objects {
    map: HashMap<String, Vec<u8>>,
    external: HashMap<String, Vec<u8>>,
    origin: Origin,
    listable: bool,
    reads: Mutex<Vec<Call>>,
}

impl Objects {
    fn take_reads(&self) -> Vec<Call> {
        std::mem::take(&mut *self.reads.lock().unwrap())
    }
}

/// Serve `opts` from `all` like a well-behaved backend: exact bounded ranges (out of bounds is
/// `InvalidInput`), suffixes with `total_size`, and `max_bytes` refused with `LimitExceeded`.
fn serve(key: &str, all: Option<&[u8]>, opts: &GetOptions<'_>) -> Result<Option<GetResult>, Error> {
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

impl Store for Objects {
    fn get<'a>(
        &'a self,
        key: &'a str,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        self.reads.lock().unwrap().push(Call::Get(key.to_string()));
        future::ready(serve(key, self.map.get(key).map(Vec::as_slice), &opts))
    }

    fn origin(&self) -> Origin {
        self.origin
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> impl Future<Output = Result<Option<Vec<String>>, Error>> + MaybeSend {
        let listing = self.listable.then(|| {
            let dir = format!("{}/", prefix.trim_matches('/'));
            let mut names: Vec<String> = self
                .map
                .keys()
                .filter_map(|k| k.strip_prefix(&dir))
                .map(|rest| rest.split('/').next().unwrap_or(rest).to_string())
                .collect();
            names.sort();
            names.dedup();
            names
        });
        future::ready(Ok(listing))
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
        future::ready(serve(uri, self.external.get(uri).map(Vec::as_slice), &opts))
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
/// length reads of a known extent never touch the backend.
fn slice(blob: &[u8], off: u64, len: u64) -> Option<Vec<u8>> {
    if len == 0 {
        return Some(Vec::new());
    }
    let end = off.checked_add(len)?;
    (end <= blob.len() as u64).then(|| blob[off as usize..end as usize].to_vec())
}

/// One chunk ref declared for a coordinate.
#[derive(Debug)]
struct Candidate {
    /// The bytes a read would return (`None`: unreadable).
    payload: Option<Vec<u8>>,
    /// The external target of a virtual ref.
    external: Option<String>,
}

/// `(array path without leading slash, coords)` -> declared chunk refs.
type Expected = HashMap<(String, Vec<u32>), Vec<Candidate>>;

/// What the harness knows independently of the store: its policy, origin and containers.
struct Rules {
    policy: EndpointPolicy,
    origin: Origin,
    containers: Containers,
    undeclared: UndeclaredContainers,
    /// Whether `containers` is trustworthy (`config.yaml` was not corrupted).
    containers_known: bool,
}

impl Rules {
    fn container_allows(&self, uri: &str) -> bool {
        match &self.containers {
            Containers::Declared(prefixes) => prefixes.iter().any(|p| {
                if let Ok(up) = UrlPrefix::new(*p) {
                    up.matches(uri)
                } else {
                    uri.starts_with(*p) && !uri.contains("..")
                }
            }),
            Containers::Undeclared => self.undeclared == UndeclaredContainers::EndpointPolicyOnly,
            Containers::Unreadable => false,
        }
    }

    fn may_read(&self, uri: &str) -> bool {
        self.policy.authorize(self.origin, uri).is_ok()
            && (!self.containers_known || self.container_allows(uri))
    }

    /// Check the backend reads of one store call. Returns the number of external reads.
    fn check_reads(&self, reads: &[Call]) -> usize {
        let mut external = 0;
        for read in reads {
            match read {
                Call::Get(key) => assert!(
                    key.starts_with("manifests/") || key.starts_with("chunks/"),
                    "opened store read repository key {key:?}"
                ),
                Call::External(uri) => {
                    external += 1;
                    assert!(
                        self.may_read(uri),
                        "backend read unauthorized external target {uri:?}"
                    );
                }
            }
        }
        external
    }
}

fn kind<T>(r: &Result<T, Error>) -> Option<ErrorKind> {
    r.as_ref().err().map(Error::kind)
}

/// Run one store call and check its backend reads; returns the result and the number of external
/// reads.
fn call<T, F: Future<Output = Result<T, Error>>>(
    rules: &Rules,
    objects: &Objects,
    fut: F,
) -> (Result<T, Error>, usize) {
    let res = block_on(fut);
    let external = rules.check_reads(&objects.take_reads());
    if kind(&res) == Some(ErrorKind::Forbidden) {
        assert_eq!(external, 0, "refused read performed external reads");
    }
    (res, external)
}

fn run(input: Input) {
    let flags = input.flags;
    let mut objects = Objects {
        map: HashMap::new(),
        external: HashMap::new(),
        origin: if flags & 1 == 1 {
            Origin::Remote
        } else {
            Origin::Local
        },
        listable: flags & 4 == 4,
        reads: Mutex::new(Vec::new()),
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
                    let (chunk, payload, external) = match &c.kind {
                        ChunkKind::Inline(b) => (
                            IcechunkTestChunk::Inline(coords.clone(), b.clone()),
                            Some(b.clone()),
                            None,
                        ),
                        ChunkKind::Native { cid, off, len } => {
                            let (o, l) = (u64::from(*off), u64::from(*len));
                            (
                                IcechunkTestChunk::Native(coords.clone(), [*cid; 12], o, l),
                                slice(&native_blob(*cid), o, l),
                                None,
                            )
                        }
                        ChunkKind::NativeHuge { cid, off, len } => (
                            IcechunkTestChunk::Native(coords.clone(), [*cid; 12], *off, *len),
                            slice(&native_blob(*cid), *off, *len),
                            None,
                        ),
                        ChunkKind::Virtual { uri, off, len } => {
                            let u = pick(VIRTUAL_URIS, *uri);
                            let (o, l) = (u64::from(*off), u64::from(*len));
                            (
                                IcechunkTestChunk::Virtual(coords.clone(), u.to_string(), o, l),
                                slice(&external_blob(u), o, l),
                                Some(u.to_string()),
                            )
                        }
                    };
                    expected
                        .entry((norm.clone(), coords))
                        .or_default()
                        .push(Candidate { payload, external });
                    chunk
                })
                .collect();
            if m.present {
                let raw = build_icechunk_manifest(mid, &[(node_id, &chunks)]);
                objects.map.insert(
                    format!("manifests/{}", encode_crockford(&mid)),
                    envelope(raw, MANIFEST_FILE_TYPE, m.compressed, m.v2_envelope),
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
            objects.external.insert((*u).to_string(), external_blob(u));
        }
    }

    let snap = [0x5a; 12];
    let snap_id = SnapshotId::new(encode_crockford(&snap)).unwrap();
    let snapshot = envelope(
        build_icechunk_snapshot(snap, br#"{"attributes":{}}"#, &specs),
        SNAPSHOT_FILE_TYPE,
        input.snapshot_compressed,
        input.snapshot_v2,
    );
    objects.map.insert(format!("snapshots/{snap_id}"), snapshot);
    let ref_json = format!(r#"{{"snapshot":"{snap_id}"}}"#).into_bytes();
    let reference = match &input.reference {
        RefSpec::Snapshot => IcechunkRef::Snapshot(snap_id.clone()),
        RefSpec::WrongSnapshotId => {
            IcechunkRef::Snapshot(SnapshotId::new(encode_crockford(&[1; 12])).unwrap())
        }
        RefSpec::BranchRefJson => {
            objects
                .map
                .insert("refs/branch.main/ref.json".into(), ref_json);
            IcechunkRef::main()
        }
        RefSpec::TagRefJson => {
            objects.map.insert("refs/tag.v1/ref.json".into(), ref_json);
            IcechunkRef::Tag(RefName::new("v1").unwrap())
        }
        RefSpec::DefaultViaRepo => {
            let repo = build_icechunk_repo_v2(&[snap], &[("main", 0)]);
            objects.map.insert(
                "repo".into(),
                envelope(repo, REPO_FILE_TYPE, true, input.snapshot_v2),
            );
            IcechunkRef::main()
        }
        RefSpec::RawSnapshot(raw) => {
            objects
                .map
                .insert(format!("snapshots/{snap_id}"), raw.clone());
            IcechunkRef::Snapshot(snap_id.clone())
        }
    };

    let has_v2_repo = matches!(input.reference, RefSpec::DefaultViaRepo);
    // `config.yaml`: fetched from the repository, passed as bytes (never in the repository, so
    // never corrupted), or ignored even when present. In a v2 repository (`repo` present),
    // `ConfigYaml::Fetch` uses the authoritative `repo` object (whose slot 9 config is absent
    // here -> `Undeclared`) and ignores any retained legacy v1 `config.yaml`.
    let config_body = input.vcc.map(|v| pick(CONFIGS, v).as_bytes().to_vec());
    let source = (flags >> 5) & 3;
    let config_yaml = match source {
        1 => ConfigYaml::Bytes(config_body.as_deref().unwrap_or_default()),
        2 => ConfigYaml::Absent,
        _ => ConfigYaml::Fetch,
    };
    let mut containers = match input.vcc {
        Some(v) if matches!(config_yaml, ConfigYaml::Bytes(_)) => containers_of(v),
        Some(v) if matches!(config_yaml, ConfigYaml::Fetch) && !has_v2_repo => containers_of(v),
        _ => Containers::Undeclared,
    };
    if source != 1
        && let Some(body) = &config_body
    {
        objects.map.insert("config.yaml".into(), body.clone());
    }
    if matches!(config_yaml, ConfigYaml::Bytes(_)) && config_body.is_none() {
        containers = Containers::Undeclared;
    }

    let mut corrupted = matches!(input.reference, RefSpec::RawSnapshot(_));
    let mut config_corrupted = false;
    if !input.mutations.is_empty() {
        let mut keys: Vec<String> = objects
            .map
            .keys()
            .filter(|k| !k.starts_with("chunks/"))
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
            config_corrupted |= matches!(config_yaml, ConfigYaml::Fetch)
                && ((!has_v2_repo && key == "config.yaml") || (has_v2_repo && key == "repo"));
        }
    }

    let limits = ReadLimits::default()
        .with_max_manifest_bytes(pick(MANIFEST_CAPS, input.max_manifest))
        .with_max_chunk_bytes(pick(CHUNK_CAPS, input.max_chunk))
        .with_max_cached_manifests(usize::from(input.max_cached % 5));
    let remote = match input.allowlist {
        Some(a) => RemoteTargets::Prefixes(vec![UrlPrefix::new(pick(ALLOWLISTS, a)).unwrap()]),
        None if flags & 0x80 != 0 => RemoteTargets::Unrestricted,
        None => RemoteTargets::PublicOnly,
    };
    let local = match (flags >> 3) & 3 {
        0 => LocalTargets::Forbidden,
        1 => LocalTargets::AnyPath,
        2 => LocalTargets::Under(vec!["/etc".into()]),
        _ => LocalTargets::Under(vec!["/srv".into()]),
    };
    let policy = EndpointPolicy::default()
        .remote_targets(remote)
        .local_targets(local);
    let undeclared = if flags & 2 == 2 {
        UndeclaredContainers::EndpointPolicyOnly
    } else {
        UndeclaredContainers::Deny
    };
    let cap = limits.max_chunk_bytes();
    let rules = Rules {
        policy: policy.clone(),
        origin: objects.origin,
        containers,
        undeclared,
        containers_known: !config_corrupted,
    };

    let objects = Arc::new(objects);
    let opened = block_on(
        IcechunkStore::builder(objects.clone())
            .version(reference)
            .config_yaml(config_yaml)
            .undeclared_containers(undeclared)
            .endpoints(policy)
            .limits(limits)
            .open(),
    );
    // Opening never reads external targets.
    let open_reads = objects.take_reads();
    assert!(
        !open_reads.iter().any(|c| matches!(c, Call::External(_))),
        "open read external targets: {open_reads:?}"
    );
    if matches!(input.reference, RefSpec::WrongSnapshotId) {
        assert!(
            opened.is_err(),
            "opened a snapshot the repository does not contain"
        );
    }
    if rules.containers_known && matches!(rules.containers, Containers::Unreadable) {
        assert!(opened.is_err(), "opened with an unreadable config.yaml");
    }
    let Ok(store) = opened else {
        return;
    };
    assert_eq!(store.snapshot_id(), &snap_id);
    assert_eq!(store.origin(), rules.origin);

    let check_cap = |b: &Bytes| assert!(b.len() <= cap, "{} bytes over cap {cap}", b.len());

    let mut all_keys = Vec::new();
    let mut all_singles = Vec::new();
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

        let single: Result<Option<Bytes>, Error> =
            call(&rules, &objects, store.get(&key, GetOptions::default()))
                .0
                .map(|r| r.map(|r| r.bytes));
        let keys = [key.as_str()];
        let (batch, _) = call(&rules, &objects, store.get_many(&keys, 2));
        if let Ok(Some(bytes)) = &single {
            check_cap(bytes);
            if !corrupted {
                let candidates = expected.get(&(path.clone(), coords.clone()));
                assert!(
                    candidates.is_some_and(|c| c.iter().any(|c| {
                        c.payload.as_deref() == Some(&bytes[..])
                            && c.external.as_deref().is_none_or(|u| rules.may_read(u))
                    })),
                    "chunk {key:?} returned bytes matching no servable declared ref"
                );
            }
            let full = ByteRange::from_offset_len(0, bytes.len() as u64).unwrap();
            let opts = GetOptions::default().with_range(GetRange::Bounded(full));
            let (ranged, _) = call(&rules, &objects, store.get(&key, opts));
            assert_eq!(
                ranged.ok().flatten().map(|r| r.bytes).as_ref(),
                Some(bytes),
                "bounded full read of {key:?} disagrees with get"
            );
        }
        match (&single, &batch) {
            (Ok(s), Ok(b)) => assert_eq!(
                s.as_ref(),
                b[0].as_ref(),
                "batch read of {key:?} disagrees with get"
            ),
            (Err(a), Err(b)) => assert_eq!(
                a.kind(),
                b.kind(),
                "get and get_many of {key:?} fail differently: {a:?} vs {b:?}"
            ),
            _ => panic!("get({key:?}) = {single:?} but get_many = {batch:?}"),
        }
        if let Ok(out) = &batch {
            out.iter().flatten().for_each(check_cap);
        }
        all_keys.push(key);
        all_singles.push(single);
    }

    // One batch over every key read: coalesced per backing object / external target, it must
    // agree with the single reads, and authorize everything before reading.
    let concurrency = usize::from(input.max_cached % 3) + 1;
    let key_refs: Vec<&str> = all_keys.iter().map(String::as_str).collect();
    let (batch, external) = call(&rules, &objects, store.get_many(&key_refs, concurrency));
    if all_singles
        .iter()
        .any(|s| kind(s) == Some(ErrorKind::Forbidden))
    {
        assert!(batch.is_err(), "batch with a forbidden key succeeded");
        assert_eq!(
            external, 0,
            "batch with a forbidden key read external targets"
        );
    }
    match &batch {
        Ok(out) => {
            assert_eq!(out.len(), all_keys.len());
            for ((k, s), b) in all_keys.iter().zip(&all_singles).zip(out) {
                assert_eq!(
                    s.as_ref().ok(),
                    Some(b),
                    "multi-key get_many disagrees with get({k:?}) = {s:?}"
                );
            }
        }
        Err(e) => assert!(
            all_singles.iter().any(Result::is_err),
            "multi-key get_many failed ({e:?}) but every single get succeeded"
        ),
    }
}

fuzz_target!(|input: Input| run(input));
