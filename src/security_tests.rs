//! Regression tests for the security / DoS findings in issue #1.

use std::future::Future;
use std::sync::Arc;

use crate::error::{Error, ErrorKind};
use crate::fixture::{
    IcechunkArraySpec, IcechunkTestChunk, build_icechunk_manifest, build_icechunk_snapshot,
    wrap_icechunk_binary,
};
use crate::icechunk::{
    COMP_ZSTD, ConfigYaml, FILE_TYPE_SNAPSHOT, IcechunkRef, IcechunkStore, SnapshotId,
    UndeclaredContainers, encode_crockford, max_raw_object_bytes, unwrap_icechunk_file,
};
use crate::kerchunk::KerchunkStore;
use crate::limits::ReadLimits;
use crate::memory::MemoryStore;
use crate::policy::{AuthorizedUri, EndpointPolicy, LocalTargets, RemoteTargets, UrlPrefix};
use crate::store::{
    ByteRange, ChunkLocation, ChunkResolver, DynStore, GetOptions, GetRange, GetResult, MaybeSend,
    Origin, Store,
};
use crate::testutil::{Call, RecordingStore, br, get, get_many, get_range, run, size};

fn recording(entries: &[(&str, &[u8])], origin: Origin) -> RecordingStore {
    let mut mem = MemoryStore::new();
    for (k, v) in entries {
        mem.insert(*k, v.to_vec());
    }
    RecordingStore::new(mem, origin)
}

fn kerchunk_manifest(refs: serde_json::Value) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({ "version": 1, "refs": refs })).unwrap()
}

fn kerchunk<S: Store>(
    inner: S,
    manifest_uri: &str,
    manifest: &[u8],
    policy: EndpointPolicy,
    limits: ReadLimits,
) -> Result<KerchunkStore<S>, Error> {
    KerchunkStore::builder(inner)
        .manifest_uri(manifest_uri)
        .endpoints(policy)
        .limits(limits)
        .parse(manifest)
}

fn get_ranges(
    store: &(impl Store + ?Sized),
    key: &str,
    ranges: &[ByteRange],
    opts: GetOptions<'_>,
) -> Result<Option<Vec<Vec<u8>>>, Error> {
    run(store.get_ranges(key, ranges, opts))
        .map(|r| r.map(|v| v.into_iter().map(|b| b.to_vec()).collect()))
}

fn get_with(
    store: &(impl Store + ?Sized),
    key: &str,
    opts: GetOptions<'_>,
) -> Result<Option<GetResult>, Error> {
    run(store.get(key, opts))
}

/// A transport that ignores [`GetOptions::max_bytes`], as a careless adapter might.
#[derive(Debug)]
struct IgnoresMaxBytes(MemoryStore);

impl Store for IgnoresMaxBytes {
    fn get<'a>(
        &'a self,
        key: &'a str,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        self.0.get(
            key,
            GetOptions {
                max_bytes: None,
                ..opts
            },
        )
    }

    fn origin(&self) -> Origin {
        self.0.origin()
    }

    fn get_external<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        self.0.get_external(
            uri,
            GetOptions {
                max_bytes: None,
                ..opts
            },
        )
    }
}

// --- Finding 1: endpoint policy -----------------------------------------------------------------

#[test]
fn remote_kerchunk_manifest_cannot_reach_local_files_even_over_a_local_backend() {
    let manifest = kerchunk_manifest(serde_json::json!({
        "a/0": ["/etc/passwd", 0, 4],
        "a/1": ["file:///etc/passwd"],
    }));
    // Even a policy that allows any local path cannot let a remote manifest reach one.
    for policy in [
        EndpointPolicy::default(),
        EndpointPolicy::default().local_targets(LocalTargets::AnyPath),
    ] {
        // The backend claims a local origin, but the manifest itself came from https://.
        let backing = recording(&[("/etc/passwd", b"root:x:0:0")], Origin::Local);
        let store = kerchunk(
            backing,
            "https://cdn.example/m.json",
            &manifest,
            policy,
            ReadLimits::default(),
        )
        .unwrap();
        assert_eq!(store.origin(), Origin::Remote);
        for key in ["a/0", "a/1"] {
            let err = get(&store, key).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::Forbidden, "{key}: {err:?}");
            let err = get_ranges(&store, key, &[br(0, 2)], GetOptions::default()).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::Forbidden, "{key}: {err:?}");
        }
        assert_eq!(
            get_many(&store, &["a/0"]).unwrap_err().kind(),
            ErrorKind::Forbidden
        );
        assert_eq!(
            get_many(&store, &["a/1"]).unwrap_err().kind(),
            ErrorKind::Forbidden
        );
        assert_eq!(
            store.inner().call_count(),
            0,
            "denied reads hit the backend"
        );
    }
}

#[test]
fn kerchunk_refuses_private_network_targets_by_default() {
    let manifest = kerchunk_manifest(serde_json::json!({
        "a/0": ["http://169.254.169.254/latest", 0, 2],
        "a/1": ["http://2130706433/x"],
    }));
    let backing = recording(
        &[("http://169.254.169.254/latest", b"secret")],
        Origin::Remote,
    );
    let store = kerchunk(
        backing,
        "https://cdn.example/m.json",
        &manifest,
        EndpointPolicy::default(),
        ReadLimits::default(),
    )
    .unwrap();
    for key in ["a/0", "a/1"] {
        assert_eq!(get(&store, key).unwrap_err().kind(), ErrorKind::Forbidden);
    }
    assert_eq!(
        get_many(&store, &["a/0", "a/1"]).unwrap_err().kind(),
        ErrorKind::Forbidden
    );
    assert_eq!(store.inner().call_count(), 0);

    // An explicit allowlist entry authorizes the endpoint.
    let backing = recording(&[("http://169.254.169.254/latest", b"ok")], Origin::Remote);
    let policy = EndpointPolicy::default().remote_targets(RemoteTargets::Prefixes(vec![
        UrlPrefix::new("http://169.254.169.254/").unwrap(),
    ]));
    let store = kerchunk(
        backing,
        "https://cdn.example/m.json",
        &manifest,
        policy,
        ReadLimits::default(),
    )
    .unwrap();
    assert_eq!(get(&store, "a/0").unwrap(), Some(b"ok".to_vec()));
    // ...but only that endpoint: the other private target is still refused.
    assert_eq!(get(&store, "a/1").unwrap_err().kind(), ErrorKind::Forbidden);
}

#[test]
fn kerchunk_local_targets_cannot_escape_the_filesystem_root() {
    let manifest = kerchunk_manifest(serde_json::json!({
        "a/0": ["../../secret"],
        "a/1": ["/srv/data/a"],
        "a/2": ["/etc/passwd"],
    }));
    let entries: &[(&str, &[u8])] = &[
        ("../secret", b"x"),
        ("/srv/data/a", b"ok"),
        ("/etc/passwd", b"root"),
    ];
    let policy =
        EndpointPolicy::default().local_targets(LocalTargets::Under(vec!["/srv/data".into()]));
    let store = kerchunk(
        recording(entries, Origin::Local),
        "refs/m.json",
        &manifest,
        policy,
        ReadLimits::default(),
    )
    .unwrap();
    assert_eq!(
        run(store.resolve("a/0")).unwrap(),
        Some(ChunkLocation::External {
            uri: Arc::from("../secret"),
            range: None,
        })
    );
    for key in ["a/0", "a/2"] {
        assert_eq!(get(&store, key).unwrap_err().kind(), ErrorKind::Forbidden);
        assert_eq!(
            get_many(&store, &[key]).unwrap_err().kind(),
            ErrorKind::Forbidden
        );
    }
    assert_eq!(store.inner().call_count(), 0);
    assert_eq!(get(&store, "a/1").unwrap(), Some(b"ok".to_vec()));

    // Without roots, traversal is still refused (only `/etc/passwd` becomes reachable).
    let store = kerchunk(
        recording(entries, Origin::Local),
        "refs/m.json",
        &manifest,
        EndpointPolicy::default().local_targets(LocalTargets::AnyPath),
        ReadLimits::default(),
    )
    .unwrap();
    assert_eq!(get(&store, "a/0").unwrap_err().kind(), ErrorKind::Forbidden);
    assert_eq!(store.inner().call_count(), 0);
    assert_eq!(get(&store, "a/2").unwrap(), Some(b"root".to_vec()));
}

/// A one-array (`/v`, one uint8 chunk) Icechunk repository whose single chunk is `chunk`.
fn one_chunk_repo(chunk: IcechunkTestChunk) -> (MemoryStore, SnapshotId) {
    let node = [3u8; 8];
    let mid = [4u8; 12];
    let snap = [5u8; 12];
    let manifest = build_icechunk_manifest(mid, &[(node, &[chunk])]);
    let snapshot = build_icechunk_snapshot(
        snap,
        b"{}",
        &[IcechunkArraySpec {
            node_id: node,
            path: "/v".into(),
            zarr_json: br#"{"data_type":"uint8","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1]}},"fill_value":0,"codecs":[{"name":"bytes"}]}"#
                .to_vec(),
            shape: vec![(1, 1)],
            dim_names: vec!["x".into()],
            manifests: vec![(mid, vec![(0, 1)])],
        }],
    );
    let snap_id = encode_crockford(&snap);
    let mut mem = MemoryStore::new();
    mem.insert(format!("snapshots/{snap_id}"), snapshot);
    mem.insert(format!("manifests/{}", encode_crockford(&mid)), manifest);
    (mem, SnapshotId::new(snap_id).unwrap())
}

#[test]
fn icechunk_virtual_chunks_obey_the_endpoint_policy() {
    const TARGET: &str = "http://[::ffff:127.0.0.1]/x";
    let (mut mem, snap_id) =
        one_chunk_repo(IcechunkTestChunk::Virtual(vec![0], TARGET.into(), 0, 1));
    mem.insert(TARGET, vec![42u8]);
    let declared = "virtual_chunk_containers:\n  - url_prefix: \"http://[::ffff:127.0.0.1]/\"\n";

    let open = |config: ConfigYaml<'_>, undeclared, policy| {
        let backing = Arc::new(RecordingStore::new(mem.clone(), Origin::Local));
        let store = run(IcechunkStore::builder(backing.clone())
            .version(IcechunkRef::Snapshot(snap_id.clone()))
            .config_yaml(config)
            .undeclared_containers(undeclared)
            .endpoints(policy)
            .open())
        .unwrap();
        backing.take_calls();
        (store, backing)
    };
    let refused = |store: &IcechunkStore<Arc<RecordingStore>>, backing: &RecordingStore| {
        assert_eq!(
            get(store, "v/c/0").unwrap_err().kind(),
            ErrorKind::Forbidden
        );
        assert_eq!(
            get_many(store, &["v/c/0"]).unwrap_err().kind(),
            ErrorKind::Forbidden
        );
        let externals = backing
            .take_calls()
            .into_iter()
            .filter(|c| matches!(c, Call::External(..) | Call::ExternalRanges(..)))
            .count();
        assert_eq!(externals, 0, "refused target reached the backend");
    };

    // No declared containers: denied by default.
    let (store, backing) = open(
        ConfigYaml::Absent,
        UndeclaredContainers::Deny,
        EndpointPolicy::default(),
    );
    refused(&store, &backing);

    // Opting out of container checks still leaves the endpoint policy: a private target.
    let (store, backing) = open(
        ConfigYaml::Absent,
        UndeclaredContainers::EndpointPolicyOnly,
        EndpointPolicy::default(),
    );
    refused(&store, &backing);

    // A declared container does not override the endpoint policy either.
    let (store, backing) = open(
        ConfigYaml::Bytes(declared.as_bytes()),
        UndeclaredContainers::Deny,
        EndpointPolicy::default(),
    );
    refused(&store, &backing);

    // A declared container plus a policy allowing private endpoints serves the chunk.
    let (store, _) = open(
        ConfigYaml::Bytes(declared.as_bytes()),
        UndeclaredContainers::Deny,
        EndpointPolicy::default().remote_targets(RemoteTargets::Unrestricted),
    );
    assert_eq!(get(&store, "v/c/0").unwrap(), Some(vec![42]));

    // ...while a policy-permitted target outside the declared containers is still refused.
    let (store, backing) = open(
        ConfigYaml::Bytes(b"virtual_chunk_containers:\n  - url_prefix: https://other.example/\n"),
        UndeclaredContainers::EndpointPolicyOnly,
        EndpointPolicy::default().remote_targets(RemoteTargets::Unrestricted),
    );
    refused(&store, &backing);
}

// --- Finding 2: template expansion budget -------------------------------------------------------

#[test]
fn kerchunk_template_expansion_is_capped_per_target() {
    let big = "x".repeat(1024);
    let target = "{{t}}".repeat(100); // 100 KiB once expanded
    let manifest = serde_json::to_vec(&serde_json::json!({
        "version": 1,
        "templates": { "t": big },
        "refs": { "a/0": [target] },
    }))
    .unwrap();
    // The cumulative budget is unlimited, so only the per-target cap can trip.
    let limits = ReadLimits::default()
        .with_max_kerchunk_expanded_bytes(usize::MAX)
        .with_max_kerchunk_target_uri_bytes(64 * 1024);
    let err = kerchunk(
        MemoryStore::new(),
        "m.json",
        &manifest,
        EndpointPolicy::default(),
        limits.clone(),
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");
    // Raising the per-target cap accepts the same manifest.
    let roomy = limits.with_max_kerchunk_target_uri_bytes(128 * 1024);
    assert!(
        kerchunk(
            MemoryStore::new(),
            "m.json",
            &manifest,
            EndpointPolicy::default(),
            roomy
        )
        .is_ok()
    );
}

#[test]
fn kerchunk_template_expansion_is_capped_cumulatively() {
    let mut refs = serde_json::Map::new();
    for i in 0..64 {
        refs.insert(
            format!("a/{i}"),
            serde_json::json!([format!("{{{{t}}}}/{i}")]),
        );
    }
    let manifest = serde_json::to_vec(&serde_json::json!({
        "version": 1,
        "templates": { "t": "s3://bucket/".repeat(64) },
        "refs": refs,
    }))
    .unwrap();
    // Each target is ~770 bytes, well under a 1 KiB per-target cap; ~49 KiB in total.
    let limits = ReadLimits::default()
        .with_max_kerchunk_target_uri_bytes(1024)
        .with_max_kerchunk_expanded_bytes(16 * 1024);
    let err = kerchunk(
        MemoryStore::new(),
        "m.json",
        &manifest,
        EndpointPolicy::default(),
        limits.clone(),
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");
    // The same per-target cap with the default cumulative budget accepts the manifest.
    let store = kerchunk(
        MemoryStore::new(),
        "m.json",
        &manifest,
        EndpointPolicy::default(),
        limits
            .with_max_kerchunk_expanded_bytes(ReadLimits::default().max_kerchunk_expanded_bytes()),
    )
    .unwrap();
    assert_eq!(store.ref_count(), 64);
    assert!(
        KerchunkStore::builder(MemoryStore::new())
            .manifest_uri("m.json")
            .parse(&manifest)
            .is_ok()
    );
}

// --- Finding 3: consistent read limits ----------------------------------------------------------

#[test]
fn kerchunk_inline_payloads_obey_max_chunk_bytes_on_the_bytes_materialised() {
    let manifest = kerchunk_manifest(serde_json::json!({
        "a/0": "0123456789abcdef",
        "a/1": "base64:AAAAAAAAAAAAAAAAAAAAAA==",
        "a/2": "tiny",
    }));
    let store = kerchunk(
        recording(&[("/data/x.bin", &[0u8; 32])], Origin::Local),
        "m.json",
        &manifest,
        EndpointPolicy::default().local_targets(LocalTargets::AnyPath),
        ReadLimits::default().with_max_chunk_bytes(8),
    )
    .unwrap();
    let limit = ErrorKind::LimitExceeded;

    // Full reads of an over-cap inline chunk fail on every path.
    for key in ["a/0", "a/1"] {
        assert_eq!(get(&store, key).unwrap_err().kind(), limit, "{key}");
        assert_eq!(get_many(&store, &[key]).unwrap_err().kind(), limit, "{key}");
        let err = get_ranges(&store, key, &[br(0, 16)], GetOptions::default()).unwrap_err();
        assert_eq!(err.kind(), limit, "{key}");
    }
    assert_eq!(get_range(&store, "a/0", 0, 16).unwrap_err().kind(), limit);
    let suffix_all = GetOptions::default().with_range(GetRange::Suffix(100));
    assert_eq!(
        get_with(&store, "a/0", suffix_all).unwrap_err().kind(),
        limit
    );
    let dup = vec!["a/0"; 64];
    assert_eq!(get_many(&store, &dup).unwrap_err().kind(), limit);
    // Resolution itself never rejects: the cap applies to reads.
    let locs = run(store.resolve_many(&dup)).unwrap();
    assert!(
        locs.iter()
            .all(|l| matches!(l, Some(ChunkLocation::Inline(b)) if b.len() == 16))
    );

    // Only the bytes a read returns count: size probes and small reads succeed.
    assert_eq!(size(&store, "a/0").unwrap(), Some(16));
    assert_eq!(
        get_range(&store, "a/0", 0, 4).unwrap(),
        Some(b"0123".to_vec())
    );
    let suffix = get_with(
        &store,
        "a/0",
        GetOptions::default().with_range(GetRange::Suffix(4)),
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        (&suffix.bytes[..], suffix.total_size),
        (&b"cdef"[..], Some(16))
    );
    assert_eq!(
        get_ranges(&store, "a/0", &[br(0, 4), br(12, 4)], GetOptions::default()).unwrap(),
        Some(vec![b"0123".to_vec(), b"cdef".to_vec()])
    );
    assert_eq!(get(&store, "a/2").unwrap(), Some(b"tiny".to_vec()));
    assert_eq!(
        get_many(&store, &["a/2"]).unwrap(),
        vec![Some(b"tiny".to_vec())]
    );
    // GetOptions::max_bytes lowers the cap per request.
    let tight = GetOptions::default().with_max_bytes(2);
    assert_eq!(get_with(&store, "a/2", tight).unwrap_err().kind(), limit);

    // The direct external entry points enforce the cap too, before reading.
    let uri = store
        .policy()
        .authorize(Origin::Local, "/data/x.bin")
        .unwrap();
    let err = run(store.get_external_ranges(&uri, &[br(0, 9)], GetOptions::default())).unwrap_err();
    assert_eq!(err.kind(), limit);
    let nine = GetOptions::default().with_range(GetRange::Bounded(br(0, 9)));
    assert_eq!(
        run(store.get_external(&uri, nine)).unwrap_err().kind(),
        limit
    );
    assert_eq!(store.inner().call_count(), 0);
    assert_eq!(
        run(store.get_external(&uri, GetOptions::default()))
            .unwrap_err()
            .kind(),
        limit
    );
}

#[test]
fn whole_object_reads_are_bounded() {
    let manifest = kerchunk_manifest(serde_json::json!({ "a/0": ["https://cdn.example/big"] }));
    let limits = ReadLimits::default().with_max_chunk_bytes(16);
    let mut mem = MemoryStore::new().with_origin(Origin::Remote);
    mem.insert("https://cdn.example/big", vec![7u8; 64]);

    let honours = kerchunk(
        RecordingStore::new(mem.clone(), Origin::Remote),
        "https://cdn.example/m.json",
        &manifest,
        EndpointPolicy::default(),
        limits.clone(),
    )
    .unwrap();
    // A transport that ignores max_bytes is caught on what comes back.
    let ignores = kerchunk(
        IgnoresMaxBytes(mem),
        "https://cdn.example/m.json",
        &manifest,
        EndpointPolicy::default(),
        limits,
    )
    .unwrap();
    for store in [DynStore::new(honours), DynStore::new(ignores)] {
        let store = &store;
        let limit = ErrorKind::LimitExceeded;
        assert_eq!(get(store, "a/0").unwrap_err().kind(), limit);
        assert_eq!(get_many(store, &["a/0"]).unwrap_err().kind(), limit);
        let err = get_ranges(store, "a/0", &[br(0, 32)], GetOptions::default()).unwrap_err();
        assert_eq!(err.kind(), limit);
        assert_eq!(get_range(store, "a/0", 0, 32).unwrap_err().kind(), limit);
        // Small sub-ranges of a large whole object are fine.
        assert_eq!(get_range(store, "a/0", 8, 16).unwrap(), Some(vec![7u8; 8]));
        assert_eq!(
            get_ranges(store, "a/0", &[br(0, 4), br(60, 4)], GetOptions::default()).unwrap(),
            Some(vec![vec![7u8; 4], vec![7u8; 4]])
        );
    }
}

#[test]
fn icechunk_snapshot_objects_are_bounded_before_decoding() {
    let snap_id = SnapshotId::new(encode_crockford(&[9u8; 12])).unwrap();
    let key = format!("snapshots/{snap_id}");
    let raw_cap = max_raw_object_bytes(4096);
    let limits = ReadLimits::default().with_max_manifest_bytes(4096);
    let open = |backing: DynStore| {
        run(IcechunkStore::builder(backing)
            .version(IcechunkRef::Snapshot(snap_id.clone()))
            .config_yaml(ConfigYaml::Absent)
            .limits(limits.clone())
            .open())
        .unwrap_err()
    };
    // Garbage that the decoder would reject as malformed: a LimitExceeded error proves the size
    // check came first.
    let mut mem = MemoryStore::new();
    mem.insert(key.clone(), vec![0u8; raw_cap + 1]);
    let err = open(DynStore::new(mem.clone()));
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");
    assert_eq!(err.key(), Some(key.as_str()));
    // Even when the transport ignores max_bytes.
    let err = open(DynStore::new(IgnoresMaxBytes(mem.clone())));
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");
    assert_eq!(err.key(), Some(key.as_str()));
    // At the raw cap, the object reaches the decoder (and is rejected as malformed).
    mem.insert(key, vec![0u8; raw_cap]);
    let err = open(DynStore::new(mem));
    assert_eq!(err.kind(), ErrorKind::InvalidMetadata, "{err:?}");
}

#[test]
fn zstd_cap_arithmetic_is_overflow_safe() {
    let payload = vec![42u8; 1000];
    let raw = wrap_icechunk_binary(FILE_TYPE_SNAPSHOT, true, &payload);
    let (_, decoded) = unwrap_icechunk_file(&raw, FILE_TYPE_SNAPSHOT, usize::MAX).unwrap();
    assert_eq!(decoded, payload);
    let (_, decoded) = unwrap_icechunk_file(&raw, FILE_TYPE_SNAPSHOT, 1000).unwrap();
    assert_eq!(decoded, payload);
    let err = unwrap_icechunk_file(&raw, FILE_TYPE_SNAPSHOT, 999).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");
    assert_eq!(max_raw_object_bytes(usize::MAX), usize::MAX);
    assert!(max_raw_object_bytes(usize::MAX - 1) >= usize::MAX - 1);
}

// --- Found by the `kerchunk_policy` fuzz target ------------------------------------------------

#[test]
fn zero_length_ranges_agree_across_read_paths_without_backend_reads() {
    // Offset far beyond the object: an empty range is still empty bytes on every path.
    let manifest = kerchunk_manifest(serde_json::json!({
        "a/0": ["https://cdn.example/a", 29696, 0],
        "a/1": ["https://cdn.example/missing", 0, 0],
    }));
    let store = kerchunk(
        recording(&[("https://cdn.example/a", b"abc")], Origin::Remote),
        "https://cdn.example/m.json",
        &manifest,
        EndpointPolicy::default(),
        ReadLimits::default(),
    )
    .unwrap();
    // Unconditional zero-length reads never touch the backend.
    for key in ["a/0", "a/1"] {
        assert_eq!(get(&store, key).unwrap(), Some(Vec::new()));
        assert_eq!(size(&store, key).unwrap(), Some(0));
        assert_eq!(
            get_ranges(&store, key, &[br(0, 0), br(0, 0)], GetOptions::default()).unwrap(),
            Some(vec![Vec::new(), Vec::new()])
        );
        assert_eq!(get_many(&store, &[key]).unwrap(), vec![Some(Vec::new())]);
        // A non-empty range past the known (empty) extent is invalid, also without reading.
        assert_eq!(
            get_range(&store, key, 0, 1).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        get_many(&store, &["a/0", "a/1"]).unwrap(),
        vec![Some(Vec::new()), Some(Vec::new())]
    );
    assert_eq!(store.inner().call_count(), 0);

    // Conditional zero-length reads consult the backend to enforce `if_match` (#59).
    let validated = GetOptions::default().with_if_match("\"v1\"");
    let res = get_with(&store, "a/0", validated).unwrap().unwrap();
    assert_eq!((res.bytes.len(), res.total_size), (0, Some(0)));
    assert_eq!(
        get_ranges(&store, "a/0", &[br(0, 0)], validated).unwrap(),
        Some(vec![Vec::new()])
    );
    assert_eq!(
        get_with(&store, "a/1", validated).unwrap_err().kind(),
        ErrorKind::Backend
    );
    assert_eq!(
        get_ranges(&store, "a/1", &[br(0, 0)], validated)
            .unwrap_err()
            .kind(),
        ErrorKind::Backend
    );
}

#[test]
fn percent_encoded_denied_hostnames_are_forbidden() {
    let policy = EndpointPolicy::default();
    for u in [
        "http://local%68ost/x",
        "http://%6cocalhost:8080/x",
        "http://metadata.google.%69nternal/x",
        "http://foo.local%68ost/x",
    ] {
        for origin in [Origin::Remote, Origin::Local] {
            let err = policy.authorize(origin, u).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::Forbidden, "{u}");
        }
    }
    assert!(
        policy
            .authorize(Origin::Remote, "http://example.com/x")
            .is_ok()
    );
}

#[test]
fn local_root_rejects_sibling_with_query_or_fragment_chars() {
    let policy =
        EndpointPolicy::default().local_targets(LocalTargets::Under(vec!["/srv/data".into()]));
    let ok = |u: &str| policy.authorize(Origin::Local, u).is_ok();
    assert!(ok("/srv/data/a"));
    assert!(ok("/srv/data"));
    assert!(!ok("/srv/data?x/secret"));
    assert!(!ok("/srv/data#x/secret"));
    assert!(!ok("/srv/data2/a"));
    assert!(!ok("/srv/data/../etc/passwd"));
    // Remote-origin stores never reach local paths, even inside the root.
    assert_eq!(
        policy
            .authorize(Origin::Remote, "/srv/data/a")
            .unwrap_err()
            .kind(),
        ErrorKind::Forbidden
    );
}

#[test]
fn icechunk_zstd_window_is_bounded_by_the_cap() {
    let mut raw = wrap_icechunk_binary(FILE_TYPE_SNAPSHOT, false, &[]);
    *raw.last_mut().unwrap() = COMP_ZSTD;
    // Zstd frame: magic, descriptor (windowed, no checksum), window = 2^26 (64 MiB), empty last block.
    raw.extend_from_slice(&[0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x80, 0x01, 0x00, 0x00]);
    let err = unwrap_icechunk_file(&raw, FILE_TYPE_SNAPSHOT, 1024).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidMetadata, "{err:?}");
}

/// Store that refuses (by panicking, so no caller can swallow it) any `get` without
/// [`GetOptions::max_bytes`].
#[derive(Debug)]
struct BoundedOnlyStore(MemoryStore);

impl Store for BoundedOnlyStore {
    fn get<'a>(
        &'a self,
        key: &'a str,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        assert!(opts.max_bytes.is_some(), "unbounded get({key})");
        self.0.get(key, opts)
    }

    fn origin(&self) -> Origin {
        Origin::Local
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> impl Future<Output = Result<Option<Vec<String>>, Error>> + MaybeSend {
        self.0.list_dir(prefix)
    }
}

#[test]
fn icechunk_probe_and_tag_resolution_use_bounded_reads() {
    let (mut mem, snap_id) = one_chunk_repo(IcechunkTestChunk::Inline(vec![0], vec![77]));
    let ref_json = format!(r#"{{"snapshot":"{snap_id}"}}"#).into_bytes();
    mem.insert(
        "config.yaml",
        b"virtual_chunk_containers:\n  - url_prefix: https://allowed.example/\n".to_vec(),
    );
    mem.insert("refs/tag.v1/ref.json", ref_json.clone());
    mem.insert("refs/tag.t/ref.json", ref_json.clone());
    mem.insert("refs/tag.t/ref.json.deleted", b"{}".to_vec());
    mem.insert("refs/branch.main/00000001.json", ref_json);
    let store = Arc::new(BoundedOnlyStore(mem));
    let limits = ReadLimits::default();
    let resolve = |r: &str| {
        run(IcechunkStore::resolve(
            &*store,
            &r.parse().unwrap(),
            &limits,
        ))
    };

    // Tag resolution must not issue an unbounded read of the deletion marker.
    assert_eq!(resolve("tag:t").unwrap_err().kind(), ErrorKind::NotFound);
    assert_eq!(resolve("tag:v1").unwrap(), snap_id);
    assert_eq!(resolve("branch:main").unwrap(), snap_id);
    assert_eq!(
        resolve("tag:missing").unwrap_err().kind(),
        ErrorKind::NotFound
    );

    // Opening (config.yaml fetch, snapshot) and reading a chunk (manifest) are bounded too.
    let repo = run(IcechunkStore::builder(store.clone())
        .version(IcechunkRef::main())
        .config_yaml(ConfigYaml::Fetch)
        .open())
    .unwrap();
    assert_eq!(repo.snapshot_id(), &snap_id);
    assert_eq!(repo.hierarchy().array("v").unwrap().shape, vec![1]);
    assert_eq!(get(&repo, "v/c/0").unwrap(), Some(vec![77]));
    assert_eq!(get_many(&repo, &["v/c/0"]).unwrap(), vec![Some(vec![77])]);
    assert!(get(&repo, "v/zarr.json").unwrap().is_some());
}

#[test]
fn kerchunk_literal_targets_obey_per_target_uri_cap() {
    let literal = format!("https://cdn.example/{}", "x".repeat(200));
    let manifest = kerchunk_manifest(serde_json::json!({ "a/0": [literal] }));
    let parse = |cap: usize| {
        kerchunk(
            MemoryStore::new(),
            "m.json",
            &manifest,
            EndpointPolicy::default(),
            ReadLimits::default().with_max_kerchunk_target_uri_bytes(cap),
        )
    };
    let err = parse(64).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");
    assert!(parse(literal.len()).is_ok());
    assert_eq!(
        parse(literal.len() - 1).unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
}
