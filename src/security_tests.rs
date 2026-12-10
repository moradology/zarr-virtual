//! Regression tests for the security / DoS findings in issue #1.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use futures_executor::block_on;

use crate::config::VirtualStoreConfig;
use crate::error::VirtualStoreError;
use crate::fixture::{
    IcechunkArraySpec, IcechunkTestChunk, build_icechunk_manifest, build_icechunk_snapshot,
    wrap_icechunk_binary,
};
use crate::hierarchy::MemoryStore;
use crate::icechunk::{
    FILE_TYPE_SNAPSHOT, IcechunkRef, IcechunkStore, encode_crockford, max_raw_object_bytes,
    unwrap_icechunk_file,
};
use crate::kerchunk::KerchunkStore;
use crate::store::{BoxFuture, ZarrStore};
use crate::virtual_store::fetch_chunk_payloads;

/// [`MemoryStore`] wrapper that counts every backend read.
#[derive(Debug, Default)]
struct RecordingStore {
    inner: MemoryStore,
    reads: Arc<AtomicUsize>,
    remote: bool,
}

impl ZarrStore for RecordingStore {
    fn get<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner.get(key)
    }

    fn is_remote_store(&self) -> bool {
        self.remote
    }
}

fn recording(entries: &[(&str, &[u8])], remote: bool) -> (RecordingStore, Arc<AtomicUsize>) {
    let mut inner = MemoryStore::new();
    for (k, v) in entries {
        inner.insert(*k, v.to_vec());
    }
    let reads = Arc::new(AtomicUsize::new(0));
    (
        RecordingStore {
            inner,
            reads: Arc::clone(&reads),
            remote,
        },
        reads,
    )
}

fn kerchunk_manifest(refs: serde_json::Value) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({ "version": 1, "refs": refs })).unwrap()
}

// --- Finding 1: endpoint policy -----------------------------------------------------------------

#[test]
fn remote_kerchunk_manifest_cannot_reach_local_files_even_over_a_local_backend() {
    // The backend claims a local origin, but the manifest itself came from https://.
    let (backing, reads) = recording(&[("/etc/passwd", b"root:x:0:0")], false);
    let manifest = kerchunk_manifest(serde_json::json!({
        "a/0": ["/etc/passwd", 0, 4],
        "a/1": ["file:///etc/passwd"],
    }));
    let store =
        KerchunkStore::from_json_bytes(backing, "https://cdn.example/m.json", &manifest).unwrap();
    assert!(store.is_remote_store());
    for key in ["a/0", "a/1"] {
        let err = block_on(store.get(key)).unwrap_err();
        assert!(
            matches!(err, VirtualStoreError::Forbidden(_)),
            "{key}: {err:?}"
        );
    }
    let keys = vec!["a/0".to_string()];
    assert!(matches!(
        block_on(fetch_chunk_payloads(&store, &keys, false, 4)),
        Err(VirtualStoreError::Forbidden(_))
    ));
    assert_eq!(
        reads.load(Ordering::SeqCst),
        0,
        "denied reads hit the backend"
    );
}

#[test]
fn kerchunk_refuses_private_network_targets_by_default() {
    let (backing, reads) = recording(&[("http://169.254.169.254/latest", b"secret")], true);
    let manifest = kerchunk_manifest(serde_json::json!({
        "a/0": ["http://169.254.169.254/latest", 0, 2],
        "a/1": ["http://2130706433/x"],
    }));
    let store =
        KerchunkStore::from_json_bytes(backing, "https://cdn.example/m.json", &manifest).unwrap();
    for key in ["a/0", "a/1"] {
        assert!(matches!(
            block_on(store.get(key)),
            Err(VirtualStoreError::Forbidden(_))
        ));
    }
    assert_eq!(reads.load(Ordering::SeqCst), 0);

    // An explicit allowlist entry authorizes the endpoint.
    let (backing, _) = recording(&[("http://169.254.169.254/latest", b"ok")], true);
    let cfg = VirtualStoreConfig::default().with_allowed_url_prefixes(["http://169.254.169.254/"]);
    let store = KerchunkStore::from_json_bytes_with_config(
        backing,
        "https://cdn.example/m.json",
        &manifest,
        cfg,
    )
    .unwrap();
    assert_eq!(block_on(store.get("a/0")).unwrap(), Some(b"ok".to_vec()));
}

#[test]
fn kerchunk_local_targets_cannot_escape_the_filesystem_root() {
    let (backing, reads) = recording(&[("../secret", b"x"), ("/srv/data/a", b"ok")], false);
    let manifest = kerchunk_manifest(serde_json::json!({
        "a/0": ["../../secret"],
        "a/1": ["/srv/data/a"],
        "a/2": ["/etc/passwd"],
    }));
    let cfg = VirtualStoreConfig::default().with_local_target_roots(["/srv/data"]);
    let store =
        KerchunkStore::from_json_bytes_with_config(backing, "refs/m.json", &manifest, cfg).unwrap();
    assert!(matches!(
        block_on(store.get("a/0")),
        Err(VirtualStoreError::Forbidden(_))
    ));
    assert!(matches!(
        block_on(store.get("a/2")),
        Err(VirtualStoreError::Forbidden(_))
    ));
    assert_eq!(reads.load(Ordering::SeqCst), 0);
    assert_eq!(block_on(store.get("a/1")).unwrap(), Some(b"ok".to_vec()));
}

#[test]
fn icechunk_virtual_chunks_obey_the_endpoint_policy() {
    block_on(async {
        let node = [3u8; 8];
        let mid = [4u8; 12];
        let snap = [5u8; 12];
        let manifest = build_icechunk_manifest(
            mid,
            &[(
                node,
                &[IcechunkTestChunk::Virtual(
                    vec![0],
                    "http://[::ffff:127.0.0.1]/x".into(),
                    0,
                    1,
                )],
            )],
        );
        let snapshot = build_icechunk_snapshot(
            snap,
            b"{}",
            &[IcechunkArraySpec {
                node_id: node,
                path: "/v".into(),
                zarr_json: br#"{"data_type":"uint8","fill_value":0,"codecs":[{"name":"bytes"}]}"#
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
        let store = IcechunkStore::open(Arc::new(mem), &IcechunkRef::Snapshot(snap_id))
            .await
            .unwrap();
        assert!(matches!(
            store.get("v/c/0").await,
            Err(VirtualStoreError::Forbidden(_))
        ));
    });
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
    let cfg = VirtualStoreConfig::default().with_max_kerchunk_target_uri_bytes(64 * 1024);
    let err =
        KerchunkStore::from_json_bytes_with_config(MemoryStore::new(), "m.json", &manifest, cfg)
            .unwrap_err();
    assert!(
        matches!(
            err,
            VirtualStoreError::CapExceeded {
                kind: "kerchunk_target_uri_bytes",
                ..
            }
        ),
        "{err:?}"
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
    let cfg = VirtualStoreConfig::default().with_max_kerchunk_expanded_bytes(16 * 1024);
    let err =
        KerchunkStore::from_json_bytes_with_config(MemoryStore::new(), "m.json", &manifest, cfg)
            .unwrap_err();
    assert!(
        matches!(
            err,
            VirtualStoreError::CapExceeded {
                kind: "kerchunk_expanded_bytes",
                ..
            }
        ),
        "{err:?}"
    );
    // The default budget accepts the same manifest.
    assert!(KerchunkStore::from_json_bytes(MemoryStore::new(), "m.json", &manifest).is_ok());
}

// --- Finding 3: consistent read limits ----------------------------------------------------------

#[test]
fn kerchunk_inline_payloads_obey_max_chunk_bytes() {
    let manifest = kerchunk_manifest(serde_json::json!({
        "a/0": "0123456789abcdef",
        "a/1": "base64:AAAAAAAAAAAAAAAAAAAAAA==",
        "a/2": "tiny",
    }));
    let cfg = VirtualStoreConfig::default().with_max_chunk_bytes(8);
    let store =
        KerchunkStore::from_json_bytes_with_config(MemoryStore::new(), "m.json", &manifest, cfg)
            .unwrap();
    for key in ["a/0", "a/1"] {
        assert!(matches!(
            block_on(store.get(key)),
            Err(VirtualStoreError::ChunkTooLarge { cap: 8, .. })
        ));
    }
    assert!(matches!(
        block_on(store.get_range("a/0", 0, 16)),
        Err(VirtualStoreError::ChunkTooLarge { .. })
    ));
    // Only the bytes a read returns count against the cap: size() and small ranges on a large
    // inline chunk succeed, matching the other stores.
    assert_eq!(block_on(store.size("a/0")).unwrap(), Some(16));
    assert_eq!(
        block_on(store.get_range("a/0", 0, 4)).unwrap(),
        Some(b"0123".to_vec())
    );
    let dup = vec!["a/0".to_string(); 64];
    assert!(matches!(
        block_on(crate::store::VirtualChunkResolver::resolve_chunks(
            &store, &dup
        )),
        Err(VirtualStoreError::ChunkTooLarge { .. })
    ));
    assert!(matches!(
        block_on(store.get_ranges_for_key("a/0", &[(0, 16)])),
        Err(VirtualStoreError::ChunkTooLarge { .. })
    ));
    let keys = vec!["a/0".to_string()];
    assert!(matches!(
        block_on(fetch_chunk_payloads(&store, &keys, false, 2)),
        Err(VirtualStoreError::ChunkTooLarge { .. })
    ));
    assert_eq!(block_on(store.get("a/2")).unwrap(), Some(b"tiny".to_vec()));
    // The direct external-range entry point enforces the cap too.
    assert!(matches!(
        block_on(store.get_external_ranges("/data/x.bin", &[(0, 9)])),
        Err(VirtualStoreError::ChunkTooLarge { cap: 8, .. })
    ));
}

#[test]
fn whole_object_reads_are_bounded() {
    let (backing, _) = recording(&[("https://cdn.example/big", &[7u8; 64])], true);
    let manifest = kerchunk_manifest(serde_json::json!({ "a/0": ["https://cdn.example/big"] }));
    let cfg = VirtualStoreConfig::default().with_max_chunk_bytes(16);
    let store = KerchunkStore::from_json_bytes_with_config(
        backing,
        "https://cdn.example/m.json",
        &manifest,
        cfg,
    )
    .unwrap();
    assert!(matches!(
        block_on(store.get("a/0")),
        Err(VirtualStoreError::ChunkTooLarge { cap: 16, .. })
    ));
}

#[test]
fn icechunk_snapshot_objects_are_bounded_before_decoding() {
    block_on(async {
        let snap = [9u8; 12];
        let snap_id = encode_crockford(&snap);
        let mut mem = MemoryStore::new();
        // A raw object far larger than the decoded cap allows.
        let mut huge = wrap_icechunk_binary(FILE_TYPE_SNAPSHOT, false, &[]);
        huge.resize(max_raw_object_bytes(4096) + 1, 0);
        mem.insert(format!("snapshots/{snap_id}"), huge);
        let cfg = VirtualStoreConfig::default().with_max_manifest_bytes(4096);
        let err =
            IcechunkStore::open_with_config(Arc::new(mem), &IcechunkRef::Snapshot(snap_id), cfg)
                .await
                .unwrap_err();
        assert!(
            matches!(
                err,
                VirtualStoreError::CapExceeded {
                    kind: "object_bytes",
                    ..
                }
            ),
            "{err:?}"
        );
    });
}

#[test]
fn zstd_cap_arithmetic_is_overflow_safe() {
    let payload = vec![42u8; 1000];
    let raw = wrap_icechunk_binary(FILE_TYPE_SNAPSHOT, true, &payload);
    let (_, decoded) = unwrap_icechunk_file(&raw, FILE_TYPE_SNAPSHOT, usize::MAX).unwrap();
    assert_eq!(decoded, payload);
    let err = unwrap_icechunk_file(&raw, FILE_TYPE_SNAPSHOT, 999).unwrap_err();
    assert!(matches!(
        err,
        VirtualStoreError::CapExceeded { cap: 999, .. }
    ));
    assert_eq!(max_raw_object_bytes(usize::MAX), usize::MAX);
}

// --- Found by the `kerchunk_policy` fuzz target ------------------------------------------------

#[test]
fn zero_length_ranges_agree_across_read_paths_without_backend_reads() {
    // Offset far beyond the object: an empty range is still empty bytes on every path.
    let (backing, reads) = recording(&[("https://cdn.example/a", b"abc")], true);
    let manifest = kerchunk_manifest(serde_json::json!({
        "a/0": ["https://cdn.example/a", 29696, 0],
        "a/1": ["https://cdn.example/missing", 0, 0],
    }));
    let store =
        KerchunkStore::from_json_bytes(backing, "https://cdn.example/m.json", &manifest).unwrap();
    for key in ["a/0", "a/1"] {
        assert_eq!(block_on(store.get(key)).unwrap(), Some(Vec::new()));
        assert_eq!(
            block_on(store.get_ranges_for_key(key, &[(0, 0), (0, 0)])).unwrap(),
            vec![Some(Vec::new()), Some(Vec::new())]
        );
        let keys = vec![key.to_string()];
        assert_eq!(
            block_on(fetch_chunk_payloads(&store, &keys, false, 2)).unwrap(),
            vec![Some(Vec::new())]
        );
    }
    assert_eq!(reads.load(Ordering::SeqCst), 0);
}

#[test]
fn percent_encoded_denied_hostnames_are_forbidden() {
    use crate::policy::authorize_endpoint;
    let cfg = VirtualStoreConfig::default();
    for u in [
        "http://local%68ost/x",
        "http://%6cocalhost:8080/x",
        "http://metadata.google.%69nternal/x",
        "http://foo.local%68ost/x",
    ] {
        assert!(authorize_endpoint(&cfg, true, u).is_err(), "{u}");
    }
}

#[test]
fn local_root_rejects_sibling_with_query_or_fragment_chars() {
    use crate::policy::authorize_endpoint;
    let cfg = VirtualStoreConfig::default().with_local_target_roots(["/srv/data"]);
    assert!(authorize_endpoint(&cfg, false, "/srv/data/a").is_ok());
    assert!(authorize_endpoint(&cfg, false, "/srv/data").is_ok());
    assert!(authorize_endpoint(&cfg, false, "/srv/data?x/secret").is_err());
    assert!(authorize_endpoint(&cfg, false, "/srv/data#x/secret").is_err());
    assert!(authorize_endpoint(&cfg, false, "/srv/data2/a").is_err());
}

#[test]
fn icechunk_zstd_window_is_bounded_by_the_cap() {
    let mut raw = wrap_icechunk_binary(FILE_TYPE_SNAPSHOT, false, &[]);
    *raw.last_mut().unwrap() = 1; // COMP_ZSTD
    // Zstd frame: magic, descriptor (windowed, no checksum), window = 2^26 (64 MiB), empty last block.
    raw.extend_from_slice(&[0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x80, 0x01, 0x00, 0x00]);
    let err = unwrap_icechunk_file(&raw, FILE_TYPE_SNAPSHOT, 1024).unwrap_err();
    assert!(
        matches!(err, VirtualStoreError::Decompress { .. }),
        "{err:?}"
    );
}

/// Store whose unbounded `get` is forbidden; only `get_bounded` may touch objects.
#[derive(Debug)]
struct BoundedOnlyStore(MemoryStore);

impl ZarrStore for BoundedOnlyStore {
    fn get<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
        panic!("unbounded get({key})");
    }

    fn get_bounded<'a>(
        &'a self,
        key: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
        self.0.get_bounded(key, max_bytes)
    }
}

#[test]
fn icechunk_probe_and_tag_resolution_use_bounded_reads() {
    use crate::icechunk::{looks_like_icechunk, resolve_snapshot_id};
    let mut mem = MemoryStore::new();
    mem.insert("config.yaml", b"x".to_vec());
    let store = BoundedOnlyStore(mem);
    assert!(block_on(looks_like_icechunk(&store, &IcechunkRef::Default)));
    // Tag resolution must not panic through an unbounded read of the deletion marker.
    let _ = block_on(resolve_snapshot_id(&store, &IcechunkRef::Tag("t".into())));
}

#[test]
fn kerchunk_literal_targets_obey_per_target_uri_cap() {
    let literal = format!("https://cdn.example/{}", "x".repeat(200));
    let manifest = kerchunk_manifest(serde_json::json!({ "a/0": [literal] }));
    let cfg = VirtualStoreConfig::default().with_max_kerchunk_target_uri_bytes(64);
    let err =
        KerchunkStore::from_json_bytes_with_config(MemoryStore::new(), "m.json", &manifest, cfg)
            .unwrap_err();
    assert!(
        matches!(
            err,
            VirtualStoreError::CapExceeded {
                kind: "kerchunk_target_uri_bytes",
                ..
            }
        ),
        "{err:?}"
    );
}
