use super::*;
use crate::config::DEFAULT_MAX_CHUNK_BYTES;
use crate::fixture::{
    IcechunkArraySpec as TestArraySpec, IcechunkTestChunk as TestChunk, build_icechunk_manifest,
    build_icechunk_repo_v2, build_icechunk_snapshot as build_test_snapshot, wrap_icechunk_binary,
};
use crate::hierarchy::MemoryStore;
use crate::store::RangeWithValidator;
use crate::virtual_store::uri_prefix_matches;
use futures_executor::block_on;
use std::collections::HashMap;

fn build_test_manifest(id: [u8; 12], node_id: [u8; 8], chunks: &[TestChunk]) -> Vec<u8> {
    build_icechunk_manifest(id, &[(node_id, chunks)])
}

#[test]
fn crockford_base32_matches_icechunk_initial_snapshot_id() {
    let initial = [
        0x0b, 0x1c, 0xc8, 0xd6, 0x78, 0x75, 0x80, 0xf0, 0xe3, 0x3a, 0x65, 0x34,
    ];
    assert_eq!(encode_crockford(&initial), "1CECHNKREP0F1RSTCMT0");
}

#[test]
fn validates_ref_tokens_and_mutual_exclusion() {
    assert!(IcechunkRef::from_parts(Some("ABC"), Some("main"), None).is_err());
    assert!(IcechunkRef::from_parts(None, Some("a"), Some("b")).is_err());
    assert!(IcechunkRef::from_parts(None, Some("../../etc"), None).is_err());
    assert!(IcechunkRef::from_parts(None, None, Some("v1/foo")).is_err());
    assert!(IcechunkRef::from_parts(Some("snap%201"), None, None).is_err());
    assert_eq!(
        IcechunkRef::from_parts(None, Some("dev"), None).unwrap(),
        IcechunkRef::Branch("dev".into())
    );
}

#[test]
fn array_zarr_json_round_trips_through_the_store() {
    block_on(async {
        let snap_id = [1; 12];
        let snapshot = build_test_snapshot(
            snap_id,
            br#"{"attributes":{}}"#,
            &[TestArraySpec {
                node_id: [1; 8],
                path: "/temp".into(),
                zarr_json: serde_json::to_vec(&serde_json::json!({
                    "data_type": "int16",
                    "codecs": [
                        {"name": "bytes", "configuration": {"endian": "little"}},
                        {"name": "zstd", "configuration": {"level": 3, "checksum": false}}
                    ],
                    "fill_value": -9,
                    "chunk_key_encoding": {"name": "default", "configuration": {"separator": "."}}
                }))
                .unwrap(),
                shape: vec![(4, 2), (6, 2)],
                dim_names: vec!["lat".into(), "lon".into()],
                manifests: vec![],
            }],
        );
        let snap_id = encode_crockford(&snap_id);
        let mut backing = MemoryStore::new();
        backing.insert(format!("snapshots/{snap_id}"), snapshot);
        let store = IcechunkStore::open(Arc::new(backing), &IcechunkRef::Snapshot(snap_id))
            .await
            .unwrap();

        let bytes = store.get("temp/zarr.json").await.unwrap().unwrap();
        let actual = ArrayMeta::from_v3(&bytes).unwrap();
        let hierarchy = store.hierarchy();
        let expected = hierarchy.array("temp").unwrap();
        assert_eq!(actual.codecs, expected.codecs);
        assert_eq!(actual.fill_value, expected.fill_value);
        assert_eq!(actual.chunk_key, expected.chunk_key);
        assert_eq!(actual.shape, expected.shape);
        assert_eq!(actual.chunk_shape, expected.chunk_shape);
        assert_eq!(actual.data_type, expected.data_type);
        assert_eq!(actual.dimension_names, expected.dimension_names);

        let document: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(document["zarr_format"], 3);
        assert_eq!(document["node_type"], "array");
    });
}

#[test]
fn icechunk_time_travel_lazy_manifests_and_vcc_security() {
    block_on(async {
        let snap_t0 = [1u8; 12];
        let snap_t1 = [2u8; 12];
        let snap_t0_id = encode_crockford(&snap_t0);
        let snap_t1_id = encode_crockford(&snap_t1);

        let man_t0 = [10u8; 12];
        let man_t1_left = [11u8; 12];
        let man_t1_right = [12u8; 12];
        let man_t0_id = encode_crockford(&man_t0);
        let man_t1_left_id = encode_crockford(&man_t1_left);
        let man_t1_right_id = encode_crockford(&man_t1_right);

        let native_chunk = [20u8; 12];
        let native_chunk_id = encode_crockford(&native_chunk);

        let node_temp = [0xA1u8; 8];
        let arr_meta = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 4],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 2] } },
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["lat", "lon"],
            "fill_value": "NaN"
        });
        let arr_meta_bytes = serde_json::to_vec(&arr_meta).unwrap();

        let s0_bytes = build_test_snapshot(
            snap_t0,
            br#"{"attributes":{}}"#,
            &[TestArraySpec {
                node_id: node_temp,
                path: "/temp".into(),
                zarr_json: arr_meta_bytes.clone(),
                shape: vec![(4, 2), (4, 2)],
                dim_names: vec!["lat".into(), "lon".into()],
                manifests: vec![(man_t0, vec![(0, 2), (0, 2)])],
            }],
        );
        let s1_bytes = build_test_snapshot(
            snap_t1,
            br#"{"attributes":{}}"#,
            &[TestArraySpec {
                node_id: node_temp,
                path: "/temp".into(),
                zarr_json: arr_meta_bytes,
                shape: vec![(4, 2), (4, 2)],
                dim_names: vec!["lat".into(), "lon".into()],
                manifests: vec![
                    (man_t1_left, vec![(0, 2), (0, 1)]),
                    (man_t1_right, vec![(0, 2), (1, 2)]),
                ],
            }],
        );

        let inline_t0: Vec<u8> = [10.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let native_t1: Vec<u8> = [99.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut mem = MemoryStore::new();
        mem.insert(
            "config.yaml",
            b"virtual_chunk_containers:\n  - url_prefix: https://allowed.example/\n".to_vec(),
        );
        // t0 snapshot pinned by tag v1.0; branch.main has old seq & newer lex-first seq!
        mem.insert(format!("snapshots/{snap_t0_id}"), s0_bytes);
        mem.insert(format!("snapshots/{snap_t1_id}"), s1_bytes);
        mem.insert(
            format!("manifests/{man_t0_id}"),
            build_test_manifest(
                man_t0,
                node_temp,
                &[TestChunk::Inline(vec![0, 0], inline_t0.clone())],
            ),
        );
        mem.insert(
            format!("manifests/{man_t1_left_id}"),
            build_test_manifest(
                man_t1_left,
                node_temp,
                &[TestChunk::Native(vec![0, 0], native_chunk, 128, 16)],
            ),
        );
        mem.insert(
            format!("manifests/{man_t1_right_id}"),
            build_test_manifest(
                man_t1_right,
                node_temp,
                &[TestChunk::Virtual(
                    vec![0, 1],
                    "https://evil.example/secret.bin".into(),
                    0,
                    16,
                )],
            ),
        );
        let mut blob = vec![0u8; 200];
        blob[128..144].copy_from_slice(&native_t1);
        mem.insert(format!("chunks/{native_chunk_id}"), blob);

        // Icechunk inverted sequence keys: lex-first wins!
        mem.insert(
            "refs/branch.main/00000001.json",
            format!(r#"{{"snapshot":"{snap_t1_id}"}}"#).into_bytes(),
        );
        mem.insert(
            "refs/branch.main/00000002.json",
            format!(r#"{{"snapshot":"{snap_t0_id}"}}"#).into_bytes(),
        );
        mem.insert(
            "refs/tag.v1.0/ref.json",
            format!(r#"{{"snapshot":"{snap_t0_id}"}}"#).into_bytes(),
        );

        let backing = Arc::new(mem);

        // Open tag=v1.0 -> reads inline t0 value (10.0)
        let store_tag = IcechunkStore::open(
            Arc::clone(&backing) as Arc<dyn ZarrStore>,
            &IcechunkRef::Tag("v1.0".into()),
        )
        .await
        .unwrap();
        assert_eq!(store_tag.snapshot_id(), snap_t0_id);
        let c0 = store_tag.get("temp/c/0/0").await.unwrap().unwrap();
        assert_eq!(c0, inline_t0);

        // Open default (branch=main) -> picks lex-first 00000001.json = t1!
        let before = backing.get_count();
        let store_main = IcechunkStore::open(
            Arc::clone(&backing) as Arc<dyn ZarrStore>,
            &IcechunkRef::Default,
        )
        .await
        .unwrap();
        assert_eq!(store_main.snapshot_id(), snap_t1_id);
        // Only man_t1_left must be fetched when querying [0, 0] (man_t1_right pruned by extents!)
        let c1 = store_main.get("temp/c/0/0").await.unwrap().unwrap();
        assert_eq!(c1, native_t1);
        let gets_used = backing.get_count() - before;
        // Must NOT fetch man_t1_right!
        assert!(
            gets_used <= 6,
            "unexpectedly eager manifest reads: {gets_used}"
        );

        // Querying [0, 1] hits unauthorized virtual chunk container -> Forbidden!
        let err = store_main.get("temp/c/0/1").await.unwrap_err();
        assert!(matches!(err, VirtualStoreError::Forbidden(_)));
    });
}

#[test]
fn vcc_prefix_matching_enforces_boundaries_and_rejects_traversal() {
    // Boundary matching
    assert!(uri_prefix_matches("s3://bucket", "s3://bucket/a.tif"));
    assert!(uri_prefix_matches("s3://bucket/", "s3://bucket/a.tif"));
    assert!(uri_prefix_matches("s3://bucket", "s3://bucket"));
    assert!(uri_prefix_matches(
        "https://cdn.example/data",
        "https://cdn.example/data?sig=abc%2Fdef"
    ));
    assert!(uri_prefix_matches(
        "https://cdn.example/data",
        "https://cdn.example/data#frag"
    ));

    // Sibling bucket / host confusion must be rejected
    assert!(!uri_prefix_matches(
        "s3://bucket",
        "s3://bucket-other/a.tif"
    ));
    assert!(!uri_prefix_matches(
        "https://cdn.example",
        "https://cdn.example.evil.test/a.tif"
    ));

    // Dot-segment and percent-encoded traversal must be rejected
    assert!(!uri_prefix_matches(
        "s3://bucket",
        "s3://bucket/../other/a.tif"
    ));
    assert!(!uri_prefix_matches(
        "s3://bucket",
        "s3://bucket/sub/../../other/a.tif"
    ));
    assert!(!uri_prefix_matches(
        "s3://bucket",
        "s3://bucket/%2e%2e/other/a.tif"
    ));
    assert!(!uri_prefix_matches(
        "s3://bucket",
        "s3://bucket/%252e%252e/other/a.tif"
    ));
    assert!(!uri_prefix_matches(
        "s3://bucket",
        "s3://bucket/..\\other\\a.tif"
    ));
}

#[test]
fn icechunk_rejects_oversized_native_and_virtual_chunk_lengths() {
    block_on(async {
        let node_temp: [u8; 8] = [0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44];
        let man_id: [u8; 12] = [0x21; 12];
        let snap_id: [u8; 12] = [0x31; 12];
        let native_cid: [u8; 12] = [0x41; 12];
        let snap_id_str = encode_crockford(&snap_id);
        let man_id_str = encode_crockford(&man_id);
        let native_cid_str = encode_crockford(&native_cid);
        let huge_len = (DEFAULT_MAX_CHUNK_BYTES as u64) + 1;

        let arr_meta = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 4],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 2] } },
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["lat", "lon"],
            "fill_value": "NaN"
        });
        let arr_meta_bytes = serde_json::to_vec(&arr_meta).unwrap();

        let mut mem = MemoryStore::new();
        mem.insert(
            "config.yaml",
            b"virtual_chunk_containers:\n  - url_prefix: https://allowed.example/\n".to_vec(),
        );
        mem.insert(
            format!("snapshots/{snap_id_str}"),
            build_test_snapshot(
                snap_id,
                br#"{"attributes":{}}"#,
                &[TestArraySpec {
                    node_id: node_temp,
                    path: "/temp".into(),
                    zarr_json: arr_meta_bytes,
                    shape: vec![(4, 2), (4, 2)],
                    dim_names: vec!["lat".into(), "lon".into()],
                    manifests: vec![(man_id, vec![(0, 2), (0, 2)])],
                }],
            ),
        );
        mem.insert(
            format!("manifests/{man_id_str}"),
            build_test_manifest(
                man_id,
                node_temp,
                &[
                    TestChunk::Native(vec![0, 0], native_cid, 0, huge_len),
                    TestChunk::Virtual(
                        vec![0, 1],
                        "https://allowed.example/blob.bin".into(),
                        0,
                        huge_len,
                    ),
                ],
            ),
        );
        mem.insert(
            "refs/branch.main/00000001.json",
            format!(r#"{{"snapshot":"{snap_id_str}"}}"#).into_bytes(),
        );

        let backing = Arc::new(mem);
        let store = IcechunkStore::open(
            Arc::clone(&backing) as Arc<dyn ZarrStore>,
            &IcechunkRef::Default,
        )
        .await
        .unwrap();

        // Native get + get_range + synthetic __icechunk_native__ key must reject oversized length.
        let err = store.get("temp/c/0/0").await.unwrap_err();
        assert!(
            matches!(err, VirtualStoreError::ChunkTooLarge { .. }),
            "{err:?}"
        );
        let err = store
            .get_range("temp/c/0/0", 0, huge_len)
            .await
            .unwrap_err();
        assert!(
            matches!(err, VirtualStoreError::ChunkTooLarge { .. }),
            "{err:?}"
        );
        // The resolver-minted StoreKey redeems through the snapshot and obeys the same cap.
        let Some(ChunkLocation::StoreKey(minted)) = store.resolve_chunk("temp/c/0/0").await.unwrap()
        else {
            panic!("native chunk should resolve to a StoreKey");
        };
        let err = store.get_resolved_store_key(&minted).await.unwrap_err();
        assert!(
            matches!(err, VirtualStoreError::ChunkTooLarge { .. }),
            "{err:?}"
        );
        // Caller-forged sentinel keys are not a way to address raw `chunks/<id>` slices.
        assert_eq!(
            store
                .get(&format!(
                    "__icechunk_native__/{native_cid_str}/0/{huge_len}"
                ))
                .await
                .unwrap(),
            None
        );

        // Virtual get + get_range + get_external_ranges must reject oversized length.
        let err = store.get("temp/c/0/1").await.unwrap_err();
        assert!(
            matches!(err, VirtualStoreError::ChunkTooLarge { .. }),
            "{err:?}"
        );
        let err = store
            .get_range("temp/c/0/1", 0, huge_len)
            .await
            .unwrap_err();
        assert!(
            matches!(err, VirtualStoreError::ChunkTooLarge { .. }),
            "{err:?}"
        );
        let err = store
            .get_external_ranges("https://allowed.example/blob.bin", &[(0, huge_len)])
            .await
            .unwrap_err();
        assert!(
            matches!(err, VirtualStoreError::ChunkTooLarge { .. }),
            "{err:?}"
        );
    });
}

#[test]
fn icechunk_sharded_array_caches_shard_index_via_get_range() {
    block_on(async {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CachingCountingBacking {
            inner: MemoryStore,
            range_cache: Mutex<HashMap<(String, u64, u64), Vec<u8>>>,
            index_range: (u64, u64),
            index_range_misses: AtomicUsize,
            range_misses: AtomicUsize,
            range_with_validator_calls: AtomicUsize,
        }

        impl ZarrStore for CachingCountingBacking {
            fn get<'a>(
                &'a self,
                key: &'a str,
            ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
                self.inner.get(key)
            }
            fn get_range<'a>(
                &'a self,
                key: &'a str,
                start: u64,
                end: u64,
            ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
                let cache_key = (key.to_string(), start, end);
                if let Some(hit) = self.range_cache.lock().unwrap().get(&cache_key).cloned() {
                    return Box::pin(async move { Ok(Some(hit)) });
                }
                self.range_misses.fetch_add(1, Ordering::Relaxed);
                if (start, end) == self.index_range {
                    self.index_range_misses.fetch_add(1, Ordering::Relaxed);
                }
                Box::pin(async move {
                    let fetched = self.inner.get_range(key, start, end).await?;
                    if let Some(ref bytes) = fetched {
                        self.range_cache
                            .lock()
                            .unwrap()
                            .insert(cache_key, bytes.clone());
                    }
                    Ok(fetched)
                })
            }
            fn get_range_with_validator<'a>(
                &'a self,
                key: &'a str,
                start: u64,
                end: u64,
            ) -> BoxFuture<'a, Result<Option<RangeWithValidator>, VirtualStoreError>> {
                self.range_with_validator_calls
                    .fetch_add(1, Ordering::Relaxed);
                Box::pin(async move {
                    Ok(self
                        .inner
                        .get_range(key, start, end)
                        .await?
                        .map(|b| (b, Some("etag-1".to_string()))))
                })
            }
            fn list_dir<'a>(
                &'a self,
                prefix: &'a str,
            ) -> BoxFuture<'a, Result<Option<Vec<String>>, VirtualStoreError>> {
                self.inner.list_dir(prefix)
            }
            fn list_prefix_objects<'a>(
                &'a self,
                prefix: &'a str,
                max_keys: usize,
            ) -> BoxFuture<'a, Result<Option<Vec<String>>, VirtualStoreError>> {
                self.inner.list_prefix_objects(prefix, max_keys)
            }
        }

        let node_temp: [u8; 8] = [0x12; 8];
        let snap_id: [u8; 12] = [0x22; 12];
        let man_id: [u8; 12] = [0x32; 12];
        let native_cid: [u8; 12] = [0x42; 12];
        let snap_id_str = encode_crockford(&snap_id);
        let man_id_str = encode_crockford(&man_id);
        let native_cid_str = encode_crockford(&native_cid);

        let arr_meta = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [1, 4],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [1, 4] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": "NaN",
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [1, 2],
                    "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
                    "index_codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
                    "index_location": "end"
                }
            }],
            "dimension_names": ["y", "x"]
        });
        let arr_meta_bytes = serde_json::to_vec(&arr_meta).unwrap();

        let mut shard_bytes = Vec::new();
        for v in [10.0f32, 20.0, 30.0, 40.0] {
            shard_bytes.extend_from_slice(&v.to_le_bytes());
        }
        // Shard index at end: two 8-byte inner chunks at offsets 0 and 8.
        shard_bytes.extend_from_slice(&0u64.to_le_bytes());
        shard_bytes.extend_from_slice(&8u64.to_le_bytes());
        shard_bytes.extend_from_slice(&8u64.to_le_bytes());
        shard_bytes.extend_from_slice(&8u64.to_le_bytes());

        let prefix_pad = 32u64;
        let mut blob = vec![0xAAu8; prefix_pad as usize];
        blob.extend_from_slice(&shard_bytes);
        blob.extend_from_slice(&[0xBBu8; 16]);

        let mut mem = MemoryStore::new();
        mem.insert(
            format!("snapshots/{snap_id_str}"),
            build_test_snapshot(
                snap_id,
                br#"{"attributes":{}}"#,
                &[TestArraySpec {
                    node_id: node_temp,
                    path: "/temp".into(),
                    zarr_json: arr_meta_bytes.clone(),
                    shape: vec![(1, 1), (4, 4)],
                    dim_names: vec!["y".into(), "x".into()],
                    manifests: vec![(man_id, vec![(0, 1), (0, 1)])],
                }],
            ),
        );
        mem.insert(
            format!("manifests/{man_id_str}"),
            build_test_manifest(
                man_id,
                node_temp,
                &[TestChunk::Native(
                    vec![0, 0],
                    native_cid,
                    prefix_pad,
                    shard_bytes.len() as u64,
                )],
            ),
        );
        mem.insert(format!("chunks/{native_cid_str}"), blob);
        mem.insert(
            "refs/branch.main/00000001.json",
            format!(r#"{{"snapshot":"{snap_id_str}"}}"#).into_bytes(),
        );

        let index_range = (prefix_pad + 16, prefix_pad + shard_bytes.len() as u64);
        let backing = Arc::new(CachingCountingBacking {
            inner: mem,
            range_cache: Mutex::new(HashMap::new()),
            index_range,
            index_range_misses: AtomicUsize::new(0),
            range_misses: AtomicUsize::new(0),
            range_with_validator_calls: AtomicUsize::new(0),
        });
        let store = IcechunkStore::open(
            Arc::clone(&backing) as Arc<dyn ZarrStore>,
            &IcechunkRef::Default,
        )
        .await
        .unwrap();

        // Shard index tail (last 2 * 16 bytes) of the native chunk, then the first inner chunk.
        let tail = store
            .get_shard_index_tail("temp/c/0/0", 32, 1, 2, 16)
            .await
            .unwrap()
            .expect("shard index tail");
        assert_eq!(tail.total_size, shard_bytes.len() as u64);
        assert_eq!(tail.start, shard_bytes.len() as u64 - 32);
        assert_eq!(tail.raw, shard_bytes[shard_bytes.len() - 32..]);
        assert_eq!(tail.validator, None);
        let c0 = store
            .get_range("temp/c/0/0", 0, 8)
            .await
            .unwrap()
            .expect("first inner chunk");
        assert_eq!(
            c0,
            [10.0f32, 20.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()
        );
        assert_eq!(
            backing.range_with_validator_calls.load(Ordering::Relaxed),
            0
        );
        assert_eq!(backing.index_range_misses.load(Ordering::Relaxed), 1);
        let misses_after_first = backing.range_misses.load(Ordering::Relaxed);
        assert_eq!(misses_after_first, 2); // 1 shard index tail + 1 inner chunk

        // Repeating both reads hits the backing range cache (0 new misses).
        let tail_again = store
            .get_shard_index_tail("temp/c/0/0", 32, 1, 2, 16)
            .await
            .unwrap()
            .expect("second tail");
        assert_eq!(tail_again.raw, tail.raw);
        let c0_again = store.get_range("temp/c/0/0", 0, 8).await.unwrap().unwrap();
        assert_eq!(c0_again, c0);
        assert_eq!(
            backing.range_misses.load(Ordering::Relaxed),
            misses_after_first
        );
        assert_eq!(backing.index_range_misses.load(Ordering::Relaxed), 1);

        // Concurrent batched reads also reuse the cache without get_range_with_validator.
        let (w1, w2) = futures_util::future::join(
            store.get_ranges_for_key("temp/c/0/0", &[(0, 8), (8, 8)]),
            store.get_ranges_for_key("temp/c/0/0", &[(0, 8), (8, 8)]),
        )
        .await;
        let (w1, w2) = (w1.unwrap(), w2.unwrap());
        assert_eq!(w1[0].as_deref(), Some(c0.as_slice()));
        assert_eq!(
            w2[1].as_deref(),
            Some(
                [30.0f32, 40.0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>()
                    .as_slice()
            )
        );
        assert_eq!(
            backing.range_with_validator_calls.load(Ordering::Relaxed),
            0
        );
        assert_eq!(backing.index_range_misses.load(Ordering::Relaxed), 1);
        // Only the not-yet-cached (8, 8) range can miss (at most once per concurrent caller).
        let final_misses = backing.range_misses.load(Ordering::Relaxed);
        assert!((misses_after_first + 1..=misses_after_first + 2).contains(&final_misses));
    });
}

fn simple_array_json() -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2],
        "data_type": "uint8",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 2] } },
        "codecs": [{"name": "bytes"}],
        "fill_value": 0
    }))
    .unwrap()
}

fn simple_snapshot(snap_id: [u8; 12], man_id: [u8; 12], node_id: [u8; 8]) -> Vec<u8> {
    build_test_snapshot(
        snap_id,
        br#"{"attributes":{"title":"root"}}"#,
        &[TestArraySpec {
            node_id,
            path: "/grp/a".into(),
            zarr_json: simple_array_json(),
            // Two chunks per axis; a single manifest covers the whole 2x2 chunk grid.
            shape: vec![(2, 2), (2, 2)],
            dim_names: vec!["y".into(), "x".into()],
            manifests: vec![(man_id, vec![(0, 2), (0, 2)])],
        }],
    )
}

#[test]
fn v2_repo_file_resolves_branches_without_ref_objects() {
    block_on(async {
        let snaps = [[1u8; 12], [2u8; 12]];
        let ids: Vec<String> = snaps.iter().map(|s| encode_crockford(s)).collect();
        let man = [9u8; 12];
        let node = [7u8; 8];
        let mut mem = MemoryStore::new();
        mem.insert(
            "repo",
            build_icechunk_repo_v2(&snaps, &[("main", 1), ("dev", 0)]),
        );
        for (snap, id) in snaps.iter().zip(&ids) {
            mem.insert(format!("snapshots/{id}"), simple_snapshot(*snap, man, node));
        }
        mem.insert(
            format!("manifests/{}", encode_crockford(&man)),
            build_icechunk_manifest(
                man,
                &[(node, &[TestChunk::Inline(vec![0, 0], vec![1, 2, 3, 4])])],
            ),
        );
        let backing: Arc<dyn ZarrStore> = Arc::new(mem);

        assert!(looks_like_icechunk(&*backing, &IcechunkRef::Default).await);
        assert_eq!(
            resolve_snapshot_id(&*backing, &IcechunkRef::Default)
                .await
                .unwrap(),
            ids[1]
        );
        assert_eq!(
            resolve_snapshot_id(&*backing, &IcechunkRef::Branch("dev".into()))
                .await
                .unwrap(),
            ids[0]
        );
        let err = resolve_snapshot_id(&*backing, &IcechunkRef::Branch("nope".into()))
            .await
            .unwrap_err();
        assert!(matches!(err, VirtualStoreError::NotFound { .. }), "{err:?}");

        let store = IcechunkStore::open(Arc::clone(&backing), &IcechunkRef::Default)
            .await
            .unwrap();
        assert_eq!(store.snapshot_id(), ids[1]);
        let h = store.hierarchy();
        assert_eq!(h.group("").unwrap().attributes["title"], "root");
        let meta = h.array("grp/a").unwrap();
        assert_eq!(meta.shape, vec![2, 2]);
        assert_eq!(meta.chunk_shape, vec![2, 2]);
        assert_eq!(
            meta.dimension_names,
            Some(vec![Some("y".into()), Some("x".into())])
        );
        assert_eq!(
            store.get("grp/a/c/0/0").await.unwrap().unwrap(),
            vec![1, 2, 3, 4]
        );
        // A hole inside the chunk grid and a key outside any array are both absent.
        assert_eq!(store.get("grp/a/c/1/1").await.unwrap(), None);
        assert_eq!(store.get("grp/b/c/0/0").await.unwrap(), None);
        assert_eq!(store.get("grp/a/c/x/y").await.unwrap(), None);
        // Group metadata is synthesized as v3 JSON.
        let group_json: Value =
            serde_json::from_slice(&store.get("zarr.json").await.unwrap().unwrap()).unwrap();
        assert_eq!(group_json["node_type"], "group");
        assert_eq!(group_json["attributes"]["title"], "root");
        assert_eq!(store.size("grp/a/c/0/0").await.unwrap(), Some(4));
    });
}

#[test]
fn icechunk_file_header_is_validated_and_decompression_is_capped() {
    let payload = vec![0x42u8; 4096];
    for zstd in [false, true] {
        let wrapped = wrap_icechunk_binary(FILE_TYPE_MANIFEST, zstd, &payload);
        let (ver, out) = unwrap_icechunk_file(&wrapped, FILE_TYPE_MANIFEST, 1 << 20).unwrap();
        assert_eq!(ver, 1);
        assert_eq!(out, payload);
        let err = unwrap_icechunk_file(&wrapped, FILE_TYPE_MANIFEST, 1024).unwrap_err();
        assert!(
            matches!(err, VirtualStoreError::CapExceeded { .. }),
            "zstd={zstd}: {err:?}"
        );
        let err = unwrap_icechunk_file(&wrapped, FILE_TYPE_SNAPSHOT, 1 << 20).unwrap_err();
        assert!(matches!(err, VirtualStoreError::BadField { .. }));
    }
    let mut v9 = wrap_icechunk_binary(FILE_TYPE_MANIFEST, false, &payload);
    v9[ICECHUNK_MAGIC.len() + IMPL_NAME_LEN] = 9;
    assert!(matches!(
        unwrap_icechunk_file(&v9, FILE_TYPE_MANIFEST, 1 << 20),
        Err(VirtualStoreError::UnsupportedVersion(9))
    ));
    let mut bad_comp = wrap_icechunk_binary(FILE_TYPE_MANIFEST, false, &payload);
    bad_comp[ICECHUNK_MAGIC.len() + IMPL_NAME_LEN + 2] = 7;
    assert!(matches!(
        unwrap_icechunk_file(&bad_comp, FILE_TYPE_MANIFEST, 1 << 20),
        Err(VirtualStoreError::Unsupported { .. })
    ));
    assert!(unwrap_icechunk_file(b"not an icechunk file", FILE_TYPE_MANIFEST, 1 << 20).is_err());
    // Corrupt zstd payloads fail cleanly instead of panicking.
    let mut corrupt = wrap_icechunk_binary(FILE_TYPE_MANIFEST, true, &payload);
    let n = corrupt.len();
    corrupt[HEADER_LEN + 6..n].fill(0xFF);
    assert!(unwrap_icechunk_file(&corrupt, FILE_TYPE_MANIFEST, 1 << 20).is_err());
}

#[test]
fn truncated_flatbuffers_are_rejected_without_panicking() {
    let snap = simple_snapshot([3; 12], [4; 12], [5; 8]);
    let (_, fb) = unwrap_icechunk_file(&snap, FILE_TYPE_SNAPSHOT, 1 << 20).unwrap();
    for cut in [0, 4, 8, fb.len() / 4, fb.len() / 2] {
        let wrapped = wrap_icechunk_binary(FILE_TYPE_SNAPSHOT, false, &fb[..cut]);
        assert!(
            parse_snapshot_bytes(&wrapped, 1 << 20).is_err(),
            "cut={cut}"
        );
    }
}

#[test]
fn config_allowlist_and_remote_ssrf_guard_apply_to_virtual_chunks() {
    block_on(async {
        let (snap, man, node) = ([6u8; 12], [8u8; 12], [9u8; 8]);
        let snap_id = encode_crockford(&snap);
        let mut mem = MemoryStore::new();
        mem.insert(
            format!("snapshots/{snap_id}"),
            simple_snapshot(snap, man, node),
        );
        mem.insert(
            format!("manifests/{}", encode_crockford(&man)),
            build_icechunk_manifest(
                man,
                &[(
                    node,
                    &[
                        TestChunk::Virtual(
                            vec![0, 0],
                            "https://ok.example/data/a.bin".into(),
                            0,
                            4,
                        ),
                        TestChunk::Virtual(vec![0, 1], "https://other.example/a.bin".into(), 0, 4),
                        TestChunk::Virtual(vec![1, 0], "/etc/passwd".into(), 0, 4),
                    ],
                )],
            ),
        );
        mem.insert("https://ok.example/data/a.bin", vec![1, 2, 3, 4]);
        mem.insert("https://other.example/a.bin", vec![5, 6, 7, 8]);
        let backing: Arc<dyn ZarrStore> = Arc::new(mem);

        // No allowlist: any URL is fetched from a non-remote backing store.
        let open = IcechunkStore::open_snapshot(Arc::clone(&backing), &snap_id)
            .await
            .unwrap();
        assert_eq!(
            open.get("grp/a/c/0/1").await.unwrap().unwrap(),
            vec![5, 6, 7, 8]
        );

        // Explicit allowlist from config (no environment variables involved).
        let cfg =
            VirtualStoreConfig::default().with_allowed_url_prefixes(["https://ok.example/data/"]);
        let store = IcechunkStore::open_snapshot_with_config(Arc::clone(&backing), &snap_id, cfg)
            .await
            .unwrap();
        assert_eq!(
            store.get("grp/a/c/0/0").await.unwrap().unwrap(),
            vec![1, 2, 3, 4]
        );
        for key in ["grp/a/c/0/1", "grp/a/c/1/0"] {
            let err = store.get(key).await.unwrap_err();
            assert!(
                matches!(err, VirtualStoreError::Forbidden(_)),
                "{key}: {err:?}"
            );
        }
        assert!(matches!(
            store.resolve_chunk("grp/a/c/0/1").await,
            Err(VirtualStoreError::Forbidden(_))
        ));
    });
}

#[test]
fn config_manifest_cap_is_enforced_when_opening_snapshots() {
    block_on(async {
        let (snap, man, node) = ([1u8; 12], [2u8; 12], [3u8; 8]);
        let snap_id = encode_crockford(&snap);
        let mut mem = MemoryStore::new();
        mem.insert(
            format!("snapshots/{snap_id}"),
            simple_snapshot(snap, man, node),
        );
        let backing: Arc<dyn ZarrStore> = Arc::new(mem);
        let cfg = VirtualStoreConfig::default().with_max_manifest_bytes(16);
        let err = IcechunkStore::open_snapshot_with_config(backing, &snap_id, cfg)
            .await
            .unwrap_err();
        assert!(
            matches!(err, VirtualStoreError::CapExceeded { .. }),
            "{err:?}"
        );
    });
}

#[test]
fn config_yaml_virtual_chunk_containers_are_parsed() {
    let yaml = "virtual_chunk_containers:\n  - url_prefix: \"s3://a/\"\n  - url_prefix: 'https://b.example'\nother: 1\n";
    assert_eq!(
        parse_vcc_policy_from_config_yaml(yaml),
        VccPolicy::Restricted(vec!["s3://a/".to_string(), "https://b.example".to_string()])
    );
    for empty in [
        "virtual_chunk_containers: []\n",
        "virtual_chunk_containers: {}\n",
        "virtual_chunk_containers:\nother: 1\n",
    ] {
        assert_eq!(
            parse_vcc_policy_from_config_yaml(empty),
            VccPolicy::Restricted(vec![]),
            "{empty:?}"
        );
    }
    assert_eq!(
        parse_vcc_policy_from_config_yaml("other: 1\n"),
        VccPolicy::Unconfigured
    );
    assert_ne!(
        IcechunkStore::config_yaml_fingerprint(Some(b"a")),
        IcechunkStore::config_yaml_fingerprint(None)
    );
}

#[test]
fn empty_virtual_chunk_containers_deny_all_virtual_targets() {
    block_on(async {
        let (snap, man, node) = ([6u8; 12], [8u8; 12], [9u8; 8]);
        let snap_id = encode_crockford(&snap);
        for yaml in [
            "virtual_chunk_containers: []\n",
            "virtual_chunk_containers: {}\n",
        ] {
            let mut mem = MemoryStore::new();
            mem.insert("config.yaml", yaml.as_bytes().to_vec());
            mem.insert(
                format!("snapshots/{snap_id}"),
                simple_snapshot(snap, man, node),
            );
            mem.insert(
                format!("manifests/{}", encode_crockford(&man)),
                build_icechunk_manifest(
                    man,
                    &[(
                        node,
                        &[TestChunk::Virtual(
                            vec![0, 0],
                            "https://any.example/a.bin".into(),
                            0,
                            4,
                        )],
                    )],
                ),
            );
            mem.insert("https://any.example/a.bin", vec![1, 2, 3, 4]);
            let backing: Arc<dyn ZarrStore> = Arc::new(mem);
            let store = IcechunkStore::open_snapshot(backing, &snap_id)
                .await
                .unwrap();
            assert!(store.virtual_chunk_container_prefixes().is_empty());
            assert!(matches!(
                store.get("grp/a/c/0/0").await,
                Err(VirtualStoreError::Forbidden(_))
            ));
            assert!(matches!(
                store.resolve_chunk("grp/a/c/0/0").await,
                Err(VirtualStoreError::Forbidden(_))
            ));
            assert!(matches!(
                store
                    .get_external_ranges("https://any.example/a.bin", &[(0, 4)])
                    .await,
                Err(VirtualStoreError::Forbidden(_))
            ));
        }
    });
}

#[test]
fn forged_native_sentinel_keys_cannot_read_raw_chunk_objects() {
    block_on(async {
        let (snap, man, node, cid) = ([6u8; 12], [8u8; 12], [9u8; 8], [0x55u8; 12]);
        let snap_id = encode_crockford(&snap);
        let chunk_key = format!("chunks/{}", encode_crockford(&cid));
        let mut mem = MemoryStore::new();
        mem.insert(
            format!("snapshots/{snap_id}"),
            simple_snapshot(snap, man, node),
        );
        mem.insert(
            format!("manifests/{}", encode_crockford(&man)),
            build_icechunk_manifest(
                man,
                &[(node, &[TestChunk::Native(vec![0, 0], cid, 2, 3)])],
            ),
        );
        // A raw object (e.g. another array's chunk) that no manifest entry points at in full.
        mem.insert(chunk_key, b"abSECRETcd".to_vec());
        let backing: Arc<dyn ZarrStore> = Arc::new(mem);
        let store = IcechunkStore::open_snapshot(backing, &snap_id)
            .await
            .unwrap();
        let cid_s = encode_crockford(&cid);

        // Legitimate native read.
        assert_eq!(store.get("grp/a/c/0/0").await.unwrap().unwrap(), b"SEC");
        // Forged sentinels (old `{id}/{off}/{len}` shape or any other) resolve to nothing.
        for forged in [
            format!("__icechunk_native__/{cid_s}/0/10"),
            format!("__icechunk_native__/{cid_s}"),
            "__icechunk_native__/grp/a/c/1/1".to_string(),
        ] {
            assert_eq!(store.get(&forged).await.unwrap(), None, "{forged}");
            assert_eq!(store.get_range(&forged, 0, 2).await.unwrap(), None);
            assert_eq!(store.size(&forged).await.unwrap(), None);
            assert_eq!(store.get_resolved_store_key(&forged).await.unwrap(), None);
        }
        // The key minted by the resolver still works through the batch path.
        let keys = vec!["grp/a/c/0/0".to_string()];
        let got = crate::virtual_store::fetch_chunk_payloads(&*store, &keys, false, 1)
            .await
            .unwrap();
        assert_eq!(got, vec![Some(b"SEC".to_vec())]);
    });
}

#[test]
fn directly_constructed_refs_are_revalidated_on_resolution() {
    block_on(async {
        let backing = MemoryStore::new();
        for bad in [
            IcechunkRef::Branch("../../etc".into()),
            IcechunkRef::Branch(String::new()),
            IcechunkRef::Tag("v1/foo".into()),
            IcechunkRef::Tag("a?b".into()),
            IcechunkRef::Snapshot("snap%201".into()),
            IcechunkRef::Snapshot("a/b".into()),
        ] {
            let err = resolve_snapshot_id(&backing, &bad).await.unwrap_err();
            assert!(
                matches!(err, VirtualStoreError::InvalidRef { .. }),
                "{bad:?}: {err:?}"
            );
            let backing: Arc<dyn ZarrStore> = Arc::new(MemoryStore::new());
            assert!(matches!(
                IcechunkStore::open(backing, &bad).await,
                Err(VirtualStoreError::InvalidRef { .. })
            ));
        }
        assert_eq!(
            resolve_snapshot_id(&backing, &IcechunkRef::Snapshot("ABC".into()))
                .await
                .unwrap(),
            "ABC"
        );
    });
}

#[test]
fn default_ref_fetches_repo_at_most_once_when_unresolvable() {
    block_on(async {
        // v2 `repo` file with only a "dev" branch: `main` cannot be resolved anywhere.
        let snaps = [[1u8; 12]];
        let mut mem = MemoryStore::new();
        mem.insert("repo", build_icechunk_repo_v2(&snaps, &[("dev", 0)]));
        let before = mem.get_count();
        let err = resolve_snapshot_id(&mem, &IcechunkRef::Default)
            .await
            .unwrap_err();
        assert!(matches!(err, VirtualStoreError::NotFound { .. }), "{err:?}");
        // One probe of refs/branch.main/ref.json plus exactly one `repo` read.
        assert_eq!(mem.get_count() - before, 2);
    });
}

#[test]
fn snapshots_with_duplicate_node_paths_are_rejected() {
    let spec = |node: u8| TestArraySpec {
        node_id: [node; 8],
        path: "/grp/a".into(),
        zarr_json: simple_array_json(),
        shape: vec![(2, 2), (2, 2)],
        dim_names: vec!["y".into(), "x".into()],
        manifests: vec![],
    };
    let raw = build_test_snapshot([3u8; 12], br#"{"attributes":{}}"#, &[spec(1), spec(2)]);
    let err = parse_snapshot_bytes(&raw, DEFAULT_MAX_CHUNK_BYTES).unwrap_err();
    assert!(err.to_string().contains("duplicate node path"), "{err}");
    // A single node still parses.
    let ok = build_test_snapshot([3u8; 12], br#"{"attributes":{}}"#, &[spec(1)]);
    assert!(parse_snapshot_bytes(&ok, DEFAULT_MAX_CHUNK_BYTES).is_ok());
}
