use super::*;
use crate::fixture::{
    FbBuilder, FbField, IcechunkArraySpec as TestArraySpec, IcechunkManifestExtras,
    IcechunkRepoV2Spec, IcechunkTestChecksum, IcechunkTestChunk as TestChunk,
    build_icechunk_manifest, build_icechunk_manifest_versioned, build_icechunk_manifest_with,
    build_icechunk_repo_v2, build_icechunk_repo_v2_with,
    build_icechunk_snapshot as build_test_snapshot, build_icechunk_snapshot_versioned,
    wrap_icechunk_binary, zstd_raw_frame,
};
use crate::hierarchy::Discovery;
use crate::memory::MemoryStore;
use crate::meta::ZarrVersion;
use crate::policy::{LocalTargets, RemoteTargets, UrlPrefix};
use crate::store::GetRange;
use crate::testutil::{Call, RecordingStore, br, get, get_many, get_range, run, size};
use std::sync::atomic::{AtomicUsize, Ordering};

// ============================================================================
// Helpers
// ============================================================================

fn build_test_manifest(id: [u8; 12], node_id: [u8; 8], chunks: &[TestChunk]) -> Vec<u8> {
    build_icechunk_manifest(id, &[(node_id, chunks)])
}

fn snapshot_ref(id: &[u8; 12]) -> IcechunkRef {
    IcechunkRef::Snapshot(SnapshotId::new(encode_crockford(id)).unwrap())
}

fn recording(mem: MemoryStore) -> Arc<RecordingStore> {
    Arc::new(RecordingStore::new(mem, Origin::Local))
}

fn builder(backing: &Arc<RecordingStore>) -> IcechunkBuilder<Arc<RecordingStore>> {
    IcechunkStore::builder(Arc::clone(backing))
}

fn open<S: Store>(b: IcechunkBuilder<S>) -> Result<IcechunkStore<S>, Error> {
    run(b.open())
}

fn prefixes(list: &[&str]) -> EndpointPolicy {
    EndpointPolicy::default().remote_targets(RemoteTargets::Prefixes(
        list.iter().map(|p| UrlPrefix::new(*p).unwrap()).collect(),
    ))
}

fn resolve_key<S: Store>(
    store: &IcechunkStore<S>,
    key: &str,
) -> Result<Option<ChunkLocation>, Error> {
    run(ChunkResolver::resolve(store, key))
}

fn get_ranges(
    store: &(impl Store + ?Sized),
    key: &str,
    ranges: &[ByteRange],
) -> Result<Option<Vec<Vec<u8>>>, Error> {
    run(store.get_ranges(key, ranges, GetOptions::default()))
        .map(|v| v.map(|v| v.into_iter().map(|b| b.to_vec()).collect()))
}

fn get_with(
    store: &(impl Store + ?Sized),
    key: &str,
    opts: GetOptions<'_>,
) -> Result<Option<GetResult>, Error> {
    run(store.get(key, opts))
}

fn is_external(call: &Call) -> bool {
    matches!(call, Call::External(..) | Call::ExternalRanges(..))
}

fn touches(calls: &[Call], prefix: &str) -> bool {
    calls.iter().any(|c| c.target().starts_with(prefix))
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn float_array_json() -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4, 4],
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 2] } },
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["lat", "lon"],
        "fill_value": "NaN"
    }))
    .unwrap()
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

/// A repository with `simple_snapshot` and one manifest holding `chunks` for `grp/a`.
fn simple_repo(snap: [u8; 12], man: [u8; 12], node: [u8; 8], chunks: &[TestChunk]) -> MemoryStore {
    let mut mem = MemoryStore::new();
    mem.insert(
        format!("snapshots/{}", encode_crockford(&snap)),
        simple_snapshot(snap, man, node),
    );
    mem.insert(
        format!("manifests/{}", encode_crockford(&man)),
        build_icechunk_manifest(man, &[(node, chunks)]),
    );
    mem
}

/// Like `build_icechunk_snapshot`, but with explicit group nodes (`(path, user_data)`) so the
/// snapshot's hierarchy is walkable through `list_dir`.
fn build_snapshot_with_groups(
    snap_id: [u8; 12],
    groups: &[(&str, &[u8])],
    arrays: &[TestArraySpec],
) -> Vec<u8> {
    let mut fb = FbBuilder::new();
    let mut node_tabs = Vec::new();
    for (i, (path, user_data)) in groups.iter().enumerate() {
        let (p, ud, gt) = (
            fb.push_str(path),
            fb.push_bytes(user_data),
            fb.push_table(1, &[]),
        );
        let node_id = [0xF0, i as u8, 0, 0, 0, 0, 0, 0];
        node_tabs.push(fb.push_table(
            5,
            &[
                (0, FbField::Inline(&node_id)),
                (1, FbField::Offset(p)),
                (2, FbField::Offset(ud)),
                (3, FbField::U8(2)), // Group
                (4, FbField::Offset(gt)),
            ],
        ));
    }
    for arr in arrays {
        let dim_bytes: Vec<[u8; 16]> = arr
            .shape
            .iter()
            .map(|&(len, nc)| {
                let mut b = [0u8; 16];
                b[0..8].copy_from_slice(&len.to_le_bytes());
                b[8..12].copy_from_slice(&nc.to_le_bytes());
                b
            })
            .collect();
        let dim_slices: Vec<&[u8]> = dim_bytes.iter().map(|b| b.as_slice()).collect();
        let shape_vec = fb.push_struct_vec(&dim_slices);
        let dn_tabs: Vec<usize> = arr
            .dim_names
            .iter()
            .map(|name| {
                let np = fb.push_str(name);
                fb.push_table(1, &[(0, FbField::Offset(np))])
            })
            .collect();
        let dn_vec = fb.push_offset_vec(&dn_tabs);
        let mr_vec = fb.push_offset_vec(&[]);
        let arr_data = fb.push_table(
            3,
            &[
                (0, FbField::Offset(shape_vec)),
                (1, FbField::Offset(dn_vec)),
                (2, FbField::Offset(mr_vec)),
            ],
        );
        let (p, ud) = (fb.push_str(&arr.path), fb.push_bytes(&arr.zarr_json));
        node_tabs.push(fb.push_table(
            5,
            &[
                (0, FbField::Inline(&arr.node_id)),
                (1, FbField::Offset(p)),
                (2, FbField::Offset(ud)),
                (3, FbField::U8(1)), // Array
                (4, FbField::Offset(arr_data)),
            ],
        ));
    }
    let nodes_vec = fb.push_offset_vec(&node_tabs);
    let root = fb.push_table(
        3,
        &[
            (0, FbField::Inline(&snap_id)),
            (2, FbField::Offset(nodes_vec)),
        ],
    );
    wrap_icechunk_binary(FILE_TYPE_SNAPSHOT, true, &fb.finish(root))
}

// ============================================================================
// Identifiers
// ============================================================================

#[test]
fn crockford_base32_matches_icechunk_initial_snapshot_id() {
    let initial = [
        0x0b, 0x1c, 0xc8, 0xd6, 0x78, 0x75, 0x80, 0xf0, 0xe3, 0x3a, 0x65, 0x34,
    ];
    assert_eq!(encode_crockford(&initial), "1CECHNKREP0F1RSTCMT0");
    assert_eq!(
        SnapshotId::new(encode_crockford(&initial))
            .unwrap()
            .as_str(),
        "1CECHNKREP0F1RSTCMT0"
    );
    assert_eq!(encode_crockford(&[]), "");
    assert_eq!(encode_crockford(&[0xFF]), "ZW");
}

#[test]
fn ref_names_snapshot_ids_and_refs_are_validated_at_construction() {
    // zarr-virtual#84: path-unsafe shapes and control characters are refused...
    for bad in [
        "",
        "../../etc",
        "..",
        ".",
        "a/../b",
        "a/./b",
        "x/..",
        "/x",
        "x/",
        "a//b",
        "/",
        "tab\there",
        "nl\n",
        "nul\0",
        "del\u{7f}",
    ] {
        let err = RefName::new(bad).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput, "{bad:?}");
    }
    assert_eq!(
        RefName::new("x".repeat(257)).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert!(RefName::new("x".repeat(256)).is_ok());
    // ...while every other name Icechunk 1.x / 2.x accepts is valid (spec v2 keeps refs inside
    // the `repo` object; see `spec_v2_ref_names_with_slashes_resolve_from_repo_object`).
    for good in [
        "main",
        "dev",
        "v1.0",
        "feature-x_y",
        "feature/x",
        "rel/1.0",
        "a..b",
        "..a",
        "a..",
        "p%q",
        "snap%201",
        "a?b",
        "a#b",
        "a b",
        "a\\b",
        "ü",
        "a@{b",
    ] {
        assert_eq!(RefName::new(good).unwrap().as_str(), good);
        assert_eq!(good.parse::<RefName>().unwrap().to_string(), good);
    }

    for bad in [
        "",
        "ABC",
        "snap%201",
        "a/b",
        "1cechnkrep0f1rstcmt0",  // lowercase
        "1CECHNKREP0F1RSTCMT",   // 19 chars
        "1CECHNKREP0F1RSTCMT00", // 21 chars
        "ICECHNKREP0F1RSTCMT0",  // `I` is not Crockford
        "1CECHNKREP0F1RSTCMU0",  // `U` is not Crockford
        "../CHNKREP0F1RSTCMT0",
    ] {
        let err = SnapshotId::new(bad).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput, "{bad:?}");
    }
    let id = SnapshotId::new("1CECHNKREP0F1RSTCMT0").unwrap();
    assert_eq!(id.to_string(), "1CECHNKREP0F1RSTCMT0");

    // Parse / Display round trip, one variant at a time (mutually exclusive by construction).
    let dev = IcechunkRef::Branch(RefName::new("dev").unwrap());
    let tag = IcechunkRef::Tag(RefName::new("v1.0").unwrap());
    let snap = IcechunkRef::Snapshot(id.clone());
    for (text, expected) in [
        ("branch:dev", &dev),
        ("tag:v1.0", &tag),
        ("snapshot:1CECHNKREP0F1RSTCMT0", &snap),
    ] {
        let parsed: IcechunkRef = text.parse().unwrap();
        assert_eq!(&parsed, expected);
        assert_eq!(parsed.to_string(), text);
        assert_eq!(parsed.to_string().parse::<IcechunkRef>().unwrap(), parsed);
    }
    assert!(snap.is_immutable());
    assert!(!dev.is_immutable() && !tag.is_immutable());
    assert_eq!(IcechunkRef::main(), "branch:main".parse().unwrap());
    assert_eq!(IcechunkRef::default(), IcechunkRef::main());

    for bad in [
        "dev",
        "",
        "branch:",
        "commit:dev",
        "Branch:dev",
        "branch:../../etc",
        "branch:a//b",
        "tag:/v1",
        "tag:v1/",
        "tag:a/./b",
        "snapshot:snap%201",
        "snapshot:ABC",
        "snapshot:a/b",
    ] {
        let err = bad.parse::<IcechunkRef>().unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput, "{bad:?}");
    }
    for good in ["branch:feature/x", "tag:rel/1.0", "tag:a?b", "branch:p%q"] {
        assert_eq!(good.parse::<IcechunkRef>().unwrap().to_string(), good);
    }
}

// ============================================================================
// Opening and reading
// ============================================================================

#[test]
fn array_zarr_json_round_trips_through_the_store() {
    let snap_id = [1; 12];
    let snapshot = build_test_snapshot(
        snap_id,
        br#"{"attributes":{}}"#,
        &[TestArraySpec {
            node_id: [1; 8],
            path: "/temp".into(),
            zarr_json: serde_json::to_vec(&serde_json::json!({
                "data_type": "int16",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 3]}},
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
    let mut backing = MemoryStore::new();
    backing.insert(
        format!("snapshots/{}", encode_crockford(&snap_id)),
        snapshot,
    );
    let store =
        open(IcechunkStore::builder(Arc::new(backing)).version(snapshot_ref(&snap_id))).unwrap();
    assert_eq!(store.snapshot_id().as_str(), encode_crockford(&snap_id));

    let bytes = get(&store, "temp/zarr.json").unwrap().unwrap();
    let actual = ArrayMeta::from_v3(&bytes).unwrap();
    let hierarchy = store.hierarchy();
    let expected = hierarchy.array("temp").unwrap();
    assert_eq!(&actual, expected);
    assert_eq!(actual.shape, vec![4, 6]);
    assert_eq!(actual.chunk_shape, vec![2, 3]);
    assert_eq!(
        actual.dimension_names,
        Some(vec![Some("lat".into()), Some("lon".into())])
    );

    let document: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(document["zarr_format"], 3);
    assert_eq!(document["node_type"], "array");
    // Leading / trailing slashes are normalized; unknown nodes are holes.
    assert_eq!(get(&store, "/temp/zarr.json").unwrap().unwrap(), bytes);
    assert_eq!(get(&store, "nope/zarr.json").unwrap(), None);
}

#[test]
fn icechunk_time_travel_lazy_manifests_and_vcc_security() {
    let snap_t0 = [1u8; 12];
    let snap_t1 = [2u8; 12];
    let snap_t0_id = encode_crockford(&snap_t0);
    let snap_t1_id = encode_crockford(&snap_t1);

    let man_t0 = [10u8; 12];
    let man_t1_left = [11u8; 12];
    let man_t1_right = [12u8; 12];
    let man_t1_left_id = encode_crockford(&man_t1_left);
    let man_t1_right_id = encode_crockford(&man_t1_right);

    let native_chunk = [20u8; 12];
    let native_chunk_id = encode_crockford(&native_chunk);
    let node_temp = [0xA1u8; 8];

    let spec = |manifests| TestArraySpec {
        node_id: node_temp,
        path: "/temp".into(),
        zarr_json: float_array_json(),
        shape: vec![(4, 2), (4, 2)],
        dim_names: vec!["lat".into(), "lon".into()],
        manifests,
    };
    let s0_bytes = build_test_snapshot(
        snap_t0,
        br#"{"attributes":{}}"#,
        &[spec(vec![(man_t0, vec![(0, 2), (0, 2)])])],
    );
    let s1_bytes = build_test_snapshot(
        snap_t1,
        br#"{"attributes":{}}"#,
        &[spec(vec![
            (man_t1_left, vec![(0, 2), (0, 1)]),
            (man_t1_right, vec![(0, 2), (1, 2)]),
        ])],
    );

    let inline_t0 = f32_bytes(&[10.0; 4]);
    let native_t1 = f32_bytes(&[99.0; 4]);

    let mut mem = MemoryStore::new();
    mem.insert(
        "config.yaml",
        b"virtual_chunk_containers:\n  - url_prefix: https://allowed.example/\n".to_vec(),
    );
    mem.insert(format!("snapshots/{snap_t0_id}"), s0_bytes);
    mem.insert(format!("snapshots/{snap_t1_id}"), s1_bytes);
    mem.insert(
        format!("manifests/{}", encode_crockford(&man_t0)),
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
    mem.insert("https://evil.example/secret.bin", vec![0xEE; 16]);
    let mut blob = vec![0u8; 200];
    blob[128..144].copy_from_slice(&native_t1);
    mem.insert(format!("chunks/{native_chunk_id}"), blob);

    // Icechunk inverted sequence keys: the lexicographically first file is the tip.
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
    let backing = recording(mem);

    // tag v1.0 -> t0, whose only chunk is inline (10.0).
    let store_tag = open(builder(&backing).version("tag:v1.0".parse().unwrap())).unwrap();
    assert_eq!(store_tag.snapshot_id().as_str(), snap_t0_id);
    assert_eq!(get(&store_tag, "temp/c/0/0").unwrap().unwrap(), inline_t0);

    // main -> lexicographically first sequence file 00000001.json = t1. Opening reads no manifest.
    backing.take_calls();
    let store_main = open(builder(&backing).version(IcechunkRef::main())).unwrap();
    assert_eq!(store_main.snapshot_id().as_str(), snap_t1_id);
    let open_calls = backing.take_calls();
    assert!(!touches(&open_calls, "manifests/"), "{open_calls:?}");
    assert!(
        open_calls.contains(&Call::List("refs/branch.main".into())),
        "{open_calls:?}"
    );

    // Reading [0, 0] fetches only man_t1_left (man_t1_right is pruned by its extents), then the
    // native slice.
    assert_eq!(get(&store_main, "temp/c/0/0").unwrap().unwrap(), native_t1);
    assert_eq!(
        backing.take_calls(),
        vec![
            Call::Get(format!("manifests/{man_t1_left_id}"), None),
            Call::Get(
                format!("chunks/{native_chunk_id}"),
                Some(GetRange::Bounded(br(128, 16)))
            ),
        ]
    );
    // The manifest is cached: a second read only touches the chunk object.
    assert_eq!(get(&store_main, "temp/c/0/0").unwrap().unwrap(), native_t1);
    assert_eq!(
        backing.take_calls(),
        vec![Call::Get(
            format!("chunks/{native_chunk_id}"),
            Some(GetRange::Bounded(br(128, 16)))
        )]
    );

    // [0, 1] is a virtual chunk outside the declared containers: Forbidden, and the target is
    // never read (even though the endpoint policy alone would allow it).
    let err = get(&store_main, "temp/c/0/1").unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Forbidden);
    assert_eq!(err.key(), Some("https://evil.example/secret.bin"));
    assert_eq!(
        resolve_key(&store_main, "temp/c/0/1").unwrap_err().kind(),
        ErrorKind::Forbidden
    );
    let calls = backing.take_calls();
    assert!(!calls.iter().any(is_external), "{calls:?}");
    assert_eq!(
        calls,
        vec![Call::Get(format!("manifests/{man_t1_right_id}"), None)]
    );
}

#[test]
fn url_prefix_matching_enforces_boundaries_and_rejects_traversal() {
    let m = |prefix: &str, uri: &str| UrlPrefix::new(prefix).unwrap().matches(uri);
    // Boundary matching
    assert!(m("s3://bucket", "s3://bucket/a.tif"));
    assert!(m("s3://bucket/", "s3://bucket/a.tif"));
    assert!(m("s3://bucket", "s3://bucket"));
    assert!(m(
        "https://cdn.example/data",
        "https://cdn.example/data?sig=abc%2Fdef"
    ));
    assert!(m(
        "https://cdn.example/data",
        "https://cdn.example/data#frag"
    ));

    // Sibling bucket / host confusion must be rejected
    assert!(!m("s3://bucket", "s3://bucket-other/a.tif"));
    assert!(!m(
        "https://cdn.example",
        "https://cdn.example.evil.test/a.tif"
    ));
    assert!(!m("s3://bucket/sub", "s3://bucket/subway/a.tif"));

    // Dot-segment and percent-encoded traversal must be rejected
    assert!(!m("s3://bucket", "s3://bucket/../other/a.tif"));
    assert!(!m("s3://bucket", "s3://bucket/sub/../../other/a.tif"));
    assert!(!m("s3://bucket", "s3://bucket/%2e%2e/other/a.tif"));
    assert!(!m("s3://bucket", "s3://bucket/%252e%252e/other/a.tif"));
    assert!(!m("s3://bucket", "s3://bucket/..\\other\\a.tif"));
    // Control characters never match.
    assert!(!m("s3://bucket", "s3://bucket/a\n.tif"));

    // Invalid prefixes are refused at construction.
    for bad in ["", "   ", "s3://bucket\n", "s3://\u{7f}"] {
        assert_eq!(
            UrlPrefix::new(bad).unwrap_err().kind(),
            ErrorKind::InvalidInput,
            "{bad:?}"
        );
    }
}

#[test]
fn oversized_chunk_lengths_are_capped_on_materialised_bytes() {
    let node_temp: [u8; 8] = [0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44];
    let man_id: [u8; 12] = [0x21; 12];
    let snap_id: [u8; 12] = [0x31; 12];
    let huge_cid: [u8; 12] = [0x41; 12];
    let small_cid: [u8; 12] = [0x51; 12];
    let huge_key = format!("chunks/{}", encode_crockford(&huge_cid));
    let small_key = format!("chunks/{}", encode_crockford(&small_cid));
    let huge_uri = "https://allowed.example/blob.bin";
    let small_uri = "https://allowed.example/small.bin";
    let huge_len = ReadLimits::default().max_chunk_bytes() as u64 + 1;
    let small: Vec<u8> = (0u8..32).collect();

    let mut mem = MemoryStore::new();
    mem.insert(
        "config.yaml",
        b"virtual_chunk_containers:\n  - url_prefix: https://allowed.example/\n".to_vec(),
    );
    mem.insert(
        format!("snapshots/{}", encode_crockford(&snap_id)),
        build_test_snapshot(
            snap_id,
            br#"{"attributes":{}}"#,
            &[TestArraySpec {
                node_id: node_temp,
                path: "/temp".into(),
                zarr_json: float_array_json(),
                shape: vec![(4, 2), (4, 2)],
                dim_names: vec!["lat".into(), "lon".into()],
                manifests: vec![(man_id, vec![(0, 2), (0, 2)])],
            }],
        ),
    );
    mem.insert(
        format!("manifests/{}", encode_crockford(&man_id)),
        build_test_manifest(
            man_id,
            node_temp,
            &[
                TestChunk::Native(vec![0, 0], huge_cid, 0, huge_len),
                TestChunk::Virtual(vec![0, 1], huge_uri.into(), 0, huge_len),
                TestChunk::Native(vec![1, 0], small_cid, 0, 32),
                TestChunk::Virtual(vec![1, 1], small_uri.into(), 0, 32),
            ],
        ),
    );
    // Real objects are far smaller than the manifest claims; only the prefix is ever read.
    mem.insert(huge_key.clone(), vec![7u8; 64]);
    mem.insert(huge_uri, vec![8u8; 64]);
    mem.insert(small_key.clone(), small.clone());
    mem.insert(small_uri, small.clone());
    mem.insert(
        "refs/branch.main/00000001.json",
        format!(r#"{{"snapshot":"{}"}}"#, encode_crockford(&snap_id)).into_bytes(),
    );
    let backing = recording(mem);
    let store = open(builder(&backing)).unwrap();

    // The resolver hands out the manifest's slice verbatim: no cap at resolution.
    assert_eq!(
        resolve_key(&store, "temp/c/0/0").unwrap(),
        Some(ChunkLocation::Store {
            key: Arc::from(huge_key.as_str()),
            range: Some(br(0, huge_len)),
        })
    );
    assert_eq!(
        resolve_key(&store, "temp/c/0/1").unwrap(),
        Some(ChunkLocation::External {
            uri: Arc::from(huge_uri),
            range: Some(br(0, huge_len)),
        })
    );

    // Whole-chunk reads over the cap fail before any chunk read, on every read path.
    for key in ["temp/c/0/0", "temp/c/0/1"] {
        backing.take_calls();
        let kind = |r: Result<(), Error>| r.unwrap_err().kind();
        assert_eq!(
            kind(get(&store, key).map(drop)),
            ErrorKind::LimitExceeded,
            "{key}"
        );
        assert_eq!(
            kind(get_range(&store, key, 0, huge_len).map(drop)),
            ErrorKind::LimitExceeded,
            "{key}"
        );
        assert_eq!(
            kind(get_ranges(&store, key, &[br(0, 4), br(0, huge_len)]).map(drop)),
            ErrorKind::LimitExceeded,
            "{key}"
        );
        assert_eq!(
            kind(get_many(&store, &[key]).map(drop)),
            ErrorKind::LimitExceeded,
            "{key}"
        );
        let calls = backing.take_calls();
        assert!(
            !touches(&calls, "chunks/") && !calls.iter().any(is_external),
            "{key}: {calls:?}"
        );
        // A sub-range within the cap succeeds.
        assert_eq!(get_range(&store, key, 0, 4).unwrap().unwrap().len(), 4);
    }
    assert_eq!(
        get_range(&store, "temp/c/0/0", 0, 4).unwrap().unwrap(),
        vec![7u8; 4]
    );
    assert_eq!(
        get_range(&store, "temp/c/0/1", 2, 6).unwrap().unwrap(),
        vec![8u8; 4]
    );

    // The store's own external entry points obey the same cap (and the declared containers).
    let auth = EndpointPolicy::default()
        .authorize(Origin::Local, huge_uri)
        .unwrap();
    backing.take_calls();
    let err = run(store.get_external_ranges(&auth, &[br(0, huge_len)])).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    let opts = GetOptions::default().with_range(GetRange::Bounded(br(0, huge_len)));
    let err = run(store.get_external(&auth, opts)).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    assert!(backing.take_calls().is_empty());

    // A lowered cap: 32-byte chunks, 16-byte limit.
    let capped =
        open(builder(&backing).limits(ReadLimits::default().with_max_chunk_bytes(16))).unwrap();
    for key in ["temp/c/1/0", "temp/c/1/1"] {
        backing.take_calls();
        assert_eq!(
            get(&capped, key).unwrap_err().kind(),
            ErrorKind::LimitExceeded,
            "{key}"
        );
        assert_eq!(
            get_many(&capped, &[key]).unwrap_err().kind(),
            ErrorKind::LimitExceeded
        );
        assert_eq!(
            get_range(&capped, key, 0, 17).unwrap_err().kind(),
            ErrorKind::LimitExceeded
        );
        assert_eq!(
            get_ranges(&capped, key, &[br(0, 17)]).unwrap_err().kind(),
            ErrorKind::LimitExceeded
        );
        // `GetOptions::max_bytes` lowers the cap further.
        let opts = GetOptions::default()
            .with_range(GetRange::Bounded(br(0, 4)))
            .with_max_bytes(2);
        assert_eq!(
            get_with(&capped, key, opts).unwrap_err().kind(),
            ErrorKind::LimitExceeded
        );
        let calls = backing.take_calls();
        assert!(
            !touches(&calls, "chunks/") && !calls.iter().any(is_external),
            "{key}: {calls:?}"
        );

        // Reads within the cap succeed: a suffix, a sub-range, a range list.
        let tail = get_with(
            &capped,
            key,
            GetOptions::default().with_range(GetRange::Suffix(4)),
        )
        .unwrap()
        .unwrap();
        assert_eq!(&tail.bytes[..], &small[28..]);
        assert_eq!(tail.total_size, Some(32));
        assert_eq!(
            get_range(&capped, key, 0, 16).unwrap().unwrap(),
            &small[..16]
        );
        assert_eq!(
            get_ranges(&capped, key, &[br(24, 8), br(0, 8)])
                .unwrap()
                .unwrap(),
            vec![small[24..].to_vec(), small[..8].to_vec()]
        );
    }
}

/// A backing store that caches bounded reads (like a range-caching HTTP layer), counts cache
/// misses, stamps every response with a validator and enforces `if_match`.
struct CachingCountingBacking {
    inner: MemoryStore,
    range_cache: Mutex<HashMap<(String, ByteRange), Bytes>>,
    index_range: ByteRange,
    index_range_misses: AtomicUsize,
    range_misses: AtomicUsize,
    if_match_requests: AtomicUsize,
}

const ETAG: &str = "\"etag-1\"";

impl Store for CachingCountingBacking {
    async fn get(&self, key: &str, opts: GetOptions<'_>) -> Result<Option<GetResult>, Error> {
        if let Some(v) = opts.if_match {
            self.if_match_requests.fetch_add(1, Ordering::Relaxed);
            if v != ETAG {
                return Err(Error::new(ErrorKind::SourceChanged, "etag mismatch").with_key(key));
            }
        }
        let Some(GetRange::Bounded(r)) = opts.range else {
            return Ok(self
                .inner
                .get(key, opts)
                .await?
                .map(|res| res.with_validator(ETAG)));
        };
        let cache_key = (key.to_string(), r);
        let hit = self.range_cache.lock().unwrap().get(&cache_key).cloned();
        if let Some(bytes) = hit {
            return Ok(Some(GetResult::new(bytes).with_validator(ETAG)));
        }
        self.range_misses.fetch_add(1, Ordering::Relaxed);
        if r == self.index_range {
            self.index_range_misses.fetch_add(1, Ordering::Relaxed);
        }
        let fetched = self.inner.get(key, opts).await?;
        if let Some(res) = &fetched {
            self.range_cache
                .lock()
                .unwrap()
                .insert(cache_key, res.bytes.clone());
        }
        Ok(fetched.map(|res| res.with_validator(ETAG)))
    }

    fn origin(&self) -> Origin {
        Origin::Local
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> impl Future<Output = Result<Option<Vec<String>>, Error>> + MaybeSend {
        self.inner.list_dir(prefix)
    }
}

#[test]
fn sharded_array_shard_index_reads_are_ranged_and_cacheable() {
    let node_temp: [u8; 8] = [0x12; 8];
    let snap_id: [u8; 12] = [0x22; 12];
    let man_id: [u8; 12] = [0x32; 12];
    let native_cid: [u8; 12] = [0x42; 12];
    let native_key = format!("chunks/{}", encode_crockford(&native_cid));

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

    let mut shard_bytes = f32_bytes(&[10.0, 20.0, 30.0, 40.0]);
    // Shard index at end: two 8-byte inner chunks at offsets 0 and 8.
    for v in [0u64, 8, 8, 8] {
        shard_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let shard_len = shard_bytes.len() as u64;

    let prefix_pad = 32u64;
    let mut blob = vec![0xAAu8; prefix_pad as usize];
    blob.extend_from_slice(&shard_bytes);
    blob.extend_from_slice(&[0xBBu8; 16]);

    let mut mem = MemoryStore::new();
    mem.insert(
        format!("snapshots/{}", encode_crockford(&snap_id)),
        build_test_snapshot(
            snap_id,
            br#"{"attributes":{}}"#,
            &[TestArraySpec {
                node_id: node_temp,
                path: "/temp".into(),
                zarr_json: serde_json::to_vec(&arr_meta).unwrap(),
                shape: vec![(1, 1), (4, 4)],
                dim_names: vec!["y".into(), "x".into()],
                manifests: vec![(man_id, vec![(0, 1), (0, 1)])],
            }],
        ),
    );
    mem.insert(
        format!("manifests/{}", encode_crockford(&man_id)),
        build_test_manifest(
            man_id,
            node_temp,
            &[TestChunk::Native(
                vec![0, 0],
                native_cid,
                prefix_pad,
                shard_len,
            )],
        ),
    );
    mem.insert(native_key.clone(), blob);
    mem.insert(
        "refs/branch.main/00000001.json",
        format!(r#"{{"snapshot":"{}"}}"#, encode_crockford(&snap_id)).into_bytes(),
    );

    // The last 32 bytes of the shard, in absolute coordinates of `chunks/<id>`.
    let index_range = ByteRange::from_bounds(prefix_pad + 16, prefix_pad + shard_len).unwrap();
    let backing = Arc::new(CachingCountingBacking {
        inner: mem,
        range_cache: Mutex::new(HashMap::new()),
        index_range,
        index_range_misses: AtomicUsize::new(0),
        range_misses: AtomicUsize::new(0),
        if_match_requests: AtomicUsize::new(0),
    });
    let store = open(IcechunkStore::builder(Arc::clone(&backing))).unwrap();

    // Shard index tail (last 2 * 16 bytes) of the native chunk, then the first inner chunk.
    let suffix = GetOptions::default().with_range(GetRange::Suffix(32));
    let tail = get_with(&store, "temp/c/0/0", suffix).unwrap().unwrap();
    assert_eq!(tail.total_size, Some(shard_len));
    assert_eq!(shard_len - tail.bytes.len() as u64, shard_len - 32);
    assert_eq!(&tail.bytes[..], &shard_bytes[shard_bytes.len() - 32..]);
    // The validator from the ranged store slice is passed through.
    assert_eq!(tail.validator.as_deref(), Some(ETAG));
    let c0 = get_range(&store, "temp/c/0/0", 0, 8).unwrap().unwrap();
    assert_eq!(c0, f32_bytes(&[10.0, 20.0]));
    assert_eq!(backing.if_match_requests.load(Ordering::Relaxed), 0);
    assert_eq!(backing.index_range_misses.load(Ordering::Relaxed), 1);
    let misses_after_first = backing.range_misses.load(Ordering::Relaxed);
    assert_eq!(misses_after_first, 2); // 1 shard index tail + 1 inner chunk

    // Repeating both reads hits the backing range cache (0 new misses).
    let tail_again = get_with(&store, "temp/c/0/0", suffix).unwrap().unwrap();
    assert_eq!(tail_again.bytes, tail.bytes);
    assert_eq!(get_range(&store, "temp/c/0/0", 0, 8).unwrap().unwrap(), c0);
    assert_eq!(
        backing.range_misses.load(Ordering::Relaxed),
        misses_after_first
    );
    assert_eq!(backing.index_range_misses.load(Ordering::Relaxed), 1);

    // Concurrent range lists also go through the cacheable bounded reads.
    let ranges = [br(0, 8), br(8, 8)];
    let (w1, w2) = run(futures_util::future::join(
        store.get_ranges("temp/c/0/0", &ranges, GetOptions::default()),
        store.get_ranges("temp/c/0/0", &ranges, GetOptions::default()),
    ));
    let (w1, w2) = (w1.unwrap().unwrap(), w2.unwrap().unwrap());
    assert_eq!(&w1[0][..], c0.as_slice());
    assert_eq!(&w2[1][..], f32_bytes(&[30.0, 40.0]).as_slice());
    assert_eq!(w1, w2);
    assert_eq!(backing.if_match_requests.load(Ordering::Relaxed), 0);
    assert_eq!(backing.index_range_misses.load(Ordering::Relaxed), 1);
    // Only the not-yet-cached (8, 8) range can miss (at most once per concurrent caller).
    let final_misses = backing.range_misses.load(Ordering::Relaxed);
    assert!((misses_after_first + 1..=misses_after_first + 2).contains(&final_misses));

    // `if_match` is forwarded to the backing read; a stale validator is `SourceChanged`.
    let opts = GetOptions::default()
        .with_range(GetRange::Bounded(br(8, 8)))
        .with_if_match(ETAG);
    let got = get_with(&store, "temp/c/0/0", opts).unwrap().unwrap();
    assert_eq!(&got.bytes[..], f32_bytes(&[30.0, 40.0]).as_slice());
    let stale = opts.with_if_match("\"etag-0\"");
    assert_eq!(
        get_with(&store, "temp/c/0/0", stale).unwrap_err().kind(),
        ErrorKind::SourceChanged
    );
    assert_eq!(backing.if_match_requests.load(Ordering::Relaxed), 2);
}

#[test]
fn v2_repo_file_resolves_branches_without_ref_objects() {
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
    let backing = Arc::new(mem);
    let limits = ReadLimits::default();
    let resolve =
        |r: &IcechunkRef| run(IcechunkStore::resolve(&*backing, r, &limits)).map(|s| s.to_string());

    assert_eq!(resolve(&IcechunkRef::main()).unwrap(), ids[1]);
    assert_eq!(resolve(&"branch:dev".parse().unwrap()).unwrap(), ids[0]);
    let err = resolve(&"branch:nope".parse().unwrap()).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NotFound, "{err:?}");
    let err = resolve(&"tag:nope".parse().unwrap()).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NotFound, "{err:?}");

    let store = open(IcechunkStore::builder(Arc::clone(&backing))).unwrap();
    assert_eq!(store.snapshot_id().as_str(), ids[1]);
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
        get(&store, "grp/a/c/0/0").unwrap().unwrap(),
        vec![1, 2, 3, 4]
    );
    // A hole inside the chunk grid and a key outside any array are both absent.
    assert_eq!(get(&store, "grp/a/c/1/1").unwrap(), None);
    assert_eq!(get(&store, "grp/b/c/0/0").unwrap(), None);
    assert_eq!(get(&store, "grp/a/c/x/y").unwrap(), None);
    // Group metadata is synthesized as v3 JSON.
    let group_json: Value =
        serde_json::from_slice(&get(&store, "zarr.json").unwrap().unwrap()).unwrap();
    assert_eq!(group_json["node_type"], "group");
    assert_eq!(group_json["attributes"]["title"], "root");
    assert_eq!(size(&store, "grp/a/c/0/0").unwrap(), Some(4));
}

// ============================================================================
// Binary envelope and FlatBuffers
// ============================================================================

#[test]
fn icechunk_file_header_is_validated_and_decompression_is_capped() {
    let payload = vec![0x42u8; 4096];
    for zstd in [false, true] {
        let wrapped = wrap_icechunk_binary(FILE_TYPE_MANIFEST, zstd, &payload);
        let (ver, out) = unwrap_icechunk_file(&wrapped, FILE_TYPE_MANIFEST, 1 << 20).unwrap();
        assert_eq!(ver, 1);
        assert_eq!(out, payload);
        // Exactly at the cap is fine; one byte under is not.
        assert!(unwrap_icechunk_file(&wrapped, FILE_TYPE_MANIFEST, payload.len()).is_ok());
        for cap in [1024, payload.len() - 1] {
            let err = unwrap_icechunk_file(&wrapped, FILE_TYPE_MANIFEST, cap).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::LimitExceeded, "zstd={zstd}: {err:?}");
        }
        let err = unwrap_icechunk_file(&wrapped, FILE_TYPE_SNAPSHOT, 1 << 20).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidMetadata);
    }
    let version_at = ICECHUNK_MAGIC.len() + IMPL_NAME_LEN;
    let mut v2 = wrap_icechunk_binary(FILE_TYPE_MANIFEST, false, &payload);
    v2[version_at] = 2;
    assert_eq!(
        unwrap_icechunk_file(&v2, FILE_TYPE_MANIFEST, 1 << 20)
            .unwrap()
            .0,
        2
    );
    for bad_version in [0u8, 3, 9] {
        let mut bad = wrap_icechunk_binary(FILE_TYPE_MANIFEST, false, &payload);
        bad[version_at] = bad_version;
        assert_eq!(
            unwrap_icechunk_file(&bad, FILE_TYPE_MANIFEST, 1 << 20)
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported,
            "version {bad_version}"
        );
    }
    let mut bad_comp = wrap_icechunk_binary(FILE_TYPE_MANIFEST, false, &payload);
    bad_comp[version_at + 2] = 7;
    assert_eq!(
        unwrap_icechunk_file(&bad_comp, FILE_TYPE_MANIFEST, 1 << 20)
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
    let header_only = &wrap_icechunk_binary(FILE_TYPE_MANIFEST, false, &[])[..HEADER_LEN - 1];
    for not_icechunk in [&b"not an icechunk file"[..], b"", header_only] {
        assert_eq!(
            unwrap_icechunk_file(not_icechunk, FILE_TYPE_MANIFEST, 1 << 20)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidMetadata
        );
    }
    // Corrupt zstd payloads fail cleanly instead of panicking.
    let mut corrupt = wrap_icechunk_binary(FILE_TYPE_MANIFEST, true, &payload);
    let n = corrupt.len();
    corrupt[HEADER_LEN + 6..n].fill(0xFF);
    assert_eq!(
        unwrap_icechunk_file(&corrupt, FILE_TYPE_MANIFEST, 1 << 20)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidMetadata
    );

    // The raw-object bound used for fetching is overflow-safe and never below the decoded cap.
    assert_eq!(max_raw_object_bytes(usize::MAX), usize::MAX);
    assert!(max_raw_object_bytes(0) >= HEADER_LEN);
    assert!(max_raw_object_bytes(1 << 20) > (1 << 20) + HEADER_LEN);
}

#[test]
fn zstd_metadata_shares_one_limit_across_frames() {
    let empty = zstd_raw_frame(b"", None);
    assert_eq!(zstd_decompress_capped(&empty, 0).unwrap(), b"");
    let mut frames = zstd_raw_frame(b"abc", None);
    frames.extend_from_slice(&[0x50, 0x2a, 0x4d, 0x18, 1, 0, 0, 0, 42]);
    frames.extend_from_slice(&zstd_windowed_frame(0x08, &[(BLOCK_RAW, 3, b"def")]));
    assert_eq!(zstd_decompress_capped(&frames, 6).unwrap(), b"abcdef");
    for cap in [0, 2, 3, 5] {
        let err = zstd_decompress_capped(&frames, cap).unwrap_err();
        assert_eq!(err.limit_exceeded(), Some((cap as u64 + 1, cap as u64)));
    }
    frames.pop();
    assert_eq!(
        zstd_decompress_capped(&frames, 6).unwrap_err().kind(),
        ErrorKind::InvalidMetadata
    );
}

#[test]
fn zstd_metadata_bounds_declared_and_streaming_output() {
    // A streaming encoder can omit the size. Two tiny RLE blocks expand to 256 KiB.
    let run = 128 * 1024;
    let frame = zstd_windowed_frame(0x38, &[(BLOCK_RLE, run, b"x".as_slice()); 2]);
    let len = 2 * run as usize;
    assert_eq!(
        zstd_decompress_capped(&frame, len).unwrap(),
        vec![b'x'; len]
    );
    let err = zstd_decompress_capped(&frame, len - 1).unwrap_err();
    assert_eq!(err.limit_exceeded(), Some((len as u64, len as u64 - 1)));

    // The same blocks with a declared size, with and without an explicit window.
    for descriptor in [0xa0, 0x80] {
        let mut declared = vec![0x28, 0xb5, 0x2f, 0xfd, descriptor];
        if descriptor == 0x80 {
            declared.push(0x38);
        }
        declared.extend_from_slice(&(len as u32).to_le_bytes());
        declared.extend_from_slice(&frame[6..]);
        assert_eq!(
            zstd_decompress_capped(&declared, len).unwrap(),
            vec![b'x'; len]
        );
        let err = zstd_decompress_capped(&declared, len - 1).unwrap_err();
        assert_eq!(err.limit_exceeded(), Some((len as u64, len as u64 - 1)));
    }

    // Neither a single segment nor an explicit small window makes this size safe.
    for descriptor in [0xe0, 0xc0] {
        let mut huge = vec![0x28, 0xb5, 0x2f, 0xfd, descriptor];
        if descriptor == 0xc0 {
            huge.push(0x08);
        }
        huge.extend_from_slice(&u64::MAX.to_le_bytes());
        huge.extend_from_slice(&[1, 0, 0]);
        let err = zstd_decompress_capped(&huge, 4096).unwrap_err();
        assert_eq!(err.limit_exceeded(), Some((4097, 4096)));
        // Only a 64-bit cap can accommodate the declaration.
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            zstd_decompress_capped(&huge, usize::MAX)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidMetadata
        );
    }
    let small = zstd_raw_frame(b"x", None);
    let decoded = zstd_decompress_capped(&small, usize::MAX).unwrap();
    assert_eq!(decoded, b"x");
    assert!(decoded.capacity() < 1024);
}

#[test]
fn zstd_metadata_rejects_corrupt_and_truncated_frames() {
    let invalid = |src: &[u8]| {
        let err = zstd_decompress_capped(src, 4096).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidMetadata, "{err}");
    };
    let mut frame = zstd_raw_frame(b"abc", None);
    for cut in 0..frame.len() {
        invalid(&frame[..cut]);
    }
    invalid(&[0x50, 0x2a, 0x4d, 0x18, 0, 0, 0, 0]);
    invalid(&[0x50, 0x2a, 0x4d, 0x18, 1, 0, 0, 0]);
    frame[5] += 1;
    invalid(&frame);
    frame[5] -= 1;
    frame[4] |= 4; // content checksum present, but incorrect
    frame.extend_from_slice(&[0; 4]);
    invalid(&frame);
    invalid(&zstd_windowed_frame(0x70, &[(BLOCK_RAW, 1, b"x")]));
}

#[test]
fn truncated_flatbuffers_are_rejected_without_panicking() {
    let snap = simple_snapshot([3; 12], [4; 12], [5; 8]);
    let man = build_icechunk_manifest(
        [4; 12],
        &[([5; 8], &[TestChunk::Inline(vec![0, 0], vec![1, 2, 3])])],
    );
    let repo = build_icechunk_repo_v2(&[[3; 12]], &[("main", 0)]);
    let max = 1 << 20;
    for (raw, ty) in [
        (&snap, FILE_TYPE_SNAPSHOT),
        (&man, FILE_TYPE_MANIFEST),
        (&repo, FILE_TYPE_REPO),
    ] {
        let (_, fb) = unwrap_icechunk_file(raw, ty, max).unwrap();
        for cut in [0, 4, 8, fb.len() / 4, fb.len() / 2] {
            let wrapped = wrap_icechunk_binary(ty, false, &fb[..cut]);
            let err = match ty {
                FILE_TYPE_SNAPSHOT => parse_snapshot_bytes(&wrapped, max).map(|_| ()),
                FILE_TYPE_MANIFEST => parse_manifest_bytes(&wrapped, max).map(|_| ()),
                _ => parse_repo_info_ref(&wrapped, &IcechunkRef::main(), max).map(|_| ()),
            }
            .unwrap_err();
            assert_eq!(
                err.kind(),
                ErrorKind::InvalidMetadata,
                "type={ty} cut={cut}"
            );
        }
    }
    // The untruncated objects parse.
    assert!(parse_snapshot_bytes(&snap, max).is_ok());
    assert!(parse_manifest_bytes(&man, max).is_ok());
    assert_eq!(
        parse_repo_info_ref(&repo, &IcechunkRef::main(), max)
            .unwrap()
            .unwrap()
            .as_str(),
        encode_crockford(&[3; 12])
    );
}

#[test]
fn snapshots_with_duplicate_node_paths_are_rejected() {
    let spec = |node: u8, path: &str| TestArraySpec {
        node_id: [node; 8],
        path: path.into(),
        zarr_json: simple_array_json(),
        shape: vec![(2, 2), (2, 2)],
        dim_names: vec!["y".into(), "x".into()],
        manifests: vec![],
    };
    let max = ReadLimits::default().max_manifest_bytes();
    for (a, b) in [
        ("/grp/a", "/grp/a"),
        ("/grp/a", "/grp/a/"),
        ("/grp/a", "grp/a"),
    ] {
        let raw = build_test_snapshot(
            [3u8; 12],
            br#"{"attributes":{}}"#,
            &[spec(1, a), spec(2, b)],
        );
        let err = parse_snapshot_bytes(&raw, max).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidMetadata, "{a:?} {b:?}");
    }
    // An array may not shadow the root group either.
    let raw = build_test_snapshot([3u8; 12], br#"{"attributes":{}}"#, &[spec(1, "/")]);
    assert_eq!(
        parse_snapshot_bytes(&raw, max).unwrap_err().kind(),
        ErrorKind::InvalidMetadata
    );
    // A single node still parses.
    let ok = build_test_snapshot([3u8; 12], br#"{"attributes":{}}"#, &[spec(1, "/grp/a")]);
    assert!(parse_snapshot_bytes(&ok, max).is_ok());

    // And the store refuses to open such a snapshot.
    let raw = build_test_snapshot(
        [3u8; 12],
        br#"{"attributes":{}}"#,
        &[spec(1, "/grp/a"), spec(2, "/grp/a")],
    );
    let mut mem = MemoryStore::new();
    mem.insert(format!("snapshots/{}", encode_crockford(&[3u8; 12])), raw);
    let err =
        open(IcechunkStore::builder(Arc::new(mem)).version(snapshot_ref(&[3u8; 12]))).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidMetadata);
}

// ============================================================================
// Virtual chunk security
// ============================================================================

#[test]
fn endpoint_allowlist_and_ssrf_guard_apply_to_virtual_chunks() {
    let (snap, man, node) = ([6u8; 12], [8u8; 12], [9u8; 8]);
    let mut mem = simple_repo(
        snap,
        man,
        node,
        &[
            TestChunk::Virtual(vec![0, 0], "https://ok.example/data/a.bin".into(), 0, 4),
            TestChunk::Virtual(vec![0, 1], "https://other.example/a.bin".into(), 0, 4),
            TestChunk::Virtual(vec![1, 0], "/etc/passwd".into(), 0, 4),
            TestChunk::Virtual(
                vec![1, 1],
                "http://169.254.169.254/latest/meta-data".into(),
                0,
                4,
            ),
        ],
    );
    mem.insert("https://ok.example/data/a.bin", vec![1, 2, 3, 4]);
    mem.insert("https://other.example/a.bin", vec![5, 6, 7, 8]);
    mem.insert("etc/passwd", vec![0xEE; 4]);
    mem.insert("http://169.254.169.254/latest/meta-data", vec![0xEE; 4]);
    let snap_ref = snapshot_ref(&snap);

    // No config.yaml + EndpointPolicyOnly + default policy: public URLs are read; local paths and
    // private-network endpoints are not.
    let backing = recording(mem.clone());
    let store = open(
        builder(&backing)
            .version(snap_ref.clone())
            .undeclared_containers(UndeclaredContainers::EndpointPolicyOnly),
    )
    .unwrap();
    assert_eq!(
        get(&store, "grp/a/c/0/1").unwrap().unwrap(),
        vec![5, 6, 7, 8]
    );
    backing.take_calls();
    for key in ["grp/a/c/1/0", "grp/a/c/1/1"] {
        let err = get(&store, key).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Forbidden, "{key}: {err:?}");
    }
    assert!(!backing.take_calls().iter().any(is_external));

    // Explicit allowlist (no environment variables involved).
    let store = open(
        builder(&backing)
            .version(snap_ref.clone())
            .undeclared_containers(UndeclaredContainers::EndpointPolicyOnly)
            .endpoints(prefixes(&["https://ok.example/data/"])),
    )
    .unwrap();
    assert_eq!(
        get(&store, "grp/a/c/0/0").unwrap().unwrap(),
        vec![1, 2, 3, 4]
    );
    backing.take_calls();
    for key in ["grp/a/c/0/1", "grp/a/c/1/0", "grp/a/c/1/1"] {
        let err = get(&store, key).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Forbidden, "{key}: {err:?}");
        let err = get_range(&store, key, 0, 2).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Forbidden, "{key}: {err:?}");
        let err = get_ranges(&store, key, &[br(0, 2)]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Forbidden, "{key}: {err:?}");
    }
    // In a batch, the refusal happens before any target is read (including the allowed one).
    let err = get_many(&store, &["grp/a/c/0/0", "grp/a/c/0/1"]).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Forbidden);
    assert!(!backing.take_calls().iter().any(is_external));
    // The endpoint policy is applied when reading, not when resolving: the resolver only
    // enforces the repository's containers.
    assert_eq!(
        resolve_key(&store, "grp/a/c/0/1").unwrap(),
        Some(ChunkLocation::External {
            uri: Arc::from("https://other.example/a.bin"),
            range: Some(br(0, 4)),
        })
    );

    // Remote-origin backing: local paths are refused even with LocalTargets::AnyPath, and
    // private-network endpoints are refused by the default remote rule.
    let remote = Arc::new(RecordingStore::new(mem, Origin::Remote));
    let store = open(
        builder(&remote)
            .version(snap_ref)
            .undeclared_containers(UndeclaredContainers::EndpointPolicyOnly)
            .endpoints(EndpointPolicy::default().local_targets(LocalTargets::AnyPath)),
    )
    .unwrap();
    assert_eq!(
        get(&store, "grp/a/c/0/0").unwrap().unwrap(),
        vec![1, 2, 3, 4]
    );
    remote.take_calls();
    for key in ["grp/a/c/1/0", "grp/a/c/1/1"] {
        let err = get(&store, key).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Forbidden, "{key}: {err:?}");
    }
    assert!(!remote.take_calls().iter().any(is_external));
}

#[test]
fn undeclared_containers_deny_by_default_and_endpoint_policy_only_is_an_opt_in() {
    let (snap, man, node) = ([6u8; 12], [8u8; 12], [9u8; 8]);
    let mut mem = simple_repo(
        snap,
        man,
        node,
        &[
            TestChunk::Virtual(vec![0, 0], "https://data.example/a.bin".into(), 0, 4),
            TestChunk::Virtual(vec![0, 1], "http://127.0.0.1/a.bin".into(), 0, 4),
            TestChunk::Virtual(vec![1, 0], "https://other.example/b.bin".into(), 0, 4),
            TestChunk::Inline(vec![1, 1], vec![9, 9, 9, 9]),
        ],
    );
    mem.insert("https://data.example/a.bin", vec![1, 2, 3, 4]);
    mem.insert("http://127.0.0.1/a.bin", vec![5, 6, 7, 8]);
    mem.insert("https://other.example/b.bin", vec![4, 3, 2, 1]);
    let backing = recording(mem.clone());
    let snap_ref = snapshot_ref(&snap);

    // Default: the repository has no config.yaml, so every virtual chunk is refused, even with
    // a wide-open endpoint policy. Non-virtual chunks still read.
    let store = open(
        builder(&backing)
            .version(snap_ref.clone())
            .endpoints(EndpointPolicy::default().remote_targets(RemoteTargets::Unrestricted)),
    )
    .unwrap();
    backing.take_calls();
    for key in ["grp/a/c/0/0", "grp/a/c/0/1", "grp/a/c/1/0"] {
        assert_eq!(
            get(&store, key).unwrap_err().kind(),
            ErrorKind::Forbidden,
            "{key}"
        );
        assert_eq!(
            resolve_key(&store, key).unwrap_err().kind(),
            ErrorKind::Forbidden,
            "{key}"
        );
    }
    assert_eq!(
        get_many(&store, &["grp/a/c/1/1", "grp/a/c/0/0"])
            .unwrap_err()
            .kind(),
        ErrorKind::Forbidden
    );
    let auth = EndpointPolicy::default()
        .authorize(Origin::Local, "https://data.example/a.bin")
        .unwrap();
    assert_eq!(
        run(store.get_external(&auth, GetOptions::default()))
            .unwrap_err()
            .kind(),
        ErrorKind::Forbidden
    );
    assert!(!backing.take_calls().iter().any(is_external));
    assert_eq!(get(&store, "grp/a/c/1/1").unwrap().unwrap(), vec![9; 4]);

    // EndpointPolicyOnly: virtual chunks pass iff the EndpointPolicy allows them.
    let store = open(
        builder(&backing)
            .version(snap_ref.clone())
            .undeclared_containers(UndeclaredContainers::EndpointPolicyOnly),
    )
    .unwrap();
    assert_eq!(
        get(&store, "grp/a/c/0/0").unwrap().unwrap(),
        vec![1, 2, 3, 4]
    );
    assert_eq!(
        get(&store, "grp/a/c/1/0").unwrap().unwrap(),
        vec![4, 3, 2, 1]
    );
    assert_eq!(
        get(&store, "grp/a/c/0/1").unwrap_err().kind(),
        ErrorKind::Forbidden
    );
    assert_eq!(
        run(store.get_external(&auth, GetOptions::default()))
            .unwrap()
            .unwrap()
            .bytes,
        Bytes::from_static(&[1, 2, 3, 4])
    );
    let store = open(
        builder(&backing)
            .version(snap_ref.clone())
            .undeclared_containers(UndeclaredContainers::EndpointPolicyOnly)
            .endpoints(prefixes(&["https://data.example/"])),
    )
    .unwrap();
    assert_eq!(
        get(&store, "grp/a/c/0/0").unwrap().unwrap(),
        vec![1, 2, 3, 4]
    );
    assert_eq!(
        get(&store, "grp/a/c/1/0").unwrap_err().kind(),
        ErrorKind::Forbidden
    );

    // A declared container list wins over EndpointPolicyOnly: it does not widen it.
    let mut declared = mem;
    declared.insert(
        "config.yaml",
        b"virtual_chunk_containers:\n  - url_prefix: https://other.example/\n".to_vec(),
    );
    let store = open(
        IcechunkStore::builder(Arc::new(declared))
            .version(snap_ref)
            .undeclared_containers(UndeclaredContainers::EndpointPolicyOnly),
    )
    .unwrap();
    assert_eq!(
        get(&store, "grp/a/c/1/0").unwrap().unwrap(),
        vec![4, 3, 2, 1]
    );
    assert_eq!(
        get(&store, "grp/a/c/0/0").unwrap_err().kind(),
        ErrorKind::Forbidden
    );
}

#[test]
fn config_yaml_source_can_be_fetched_supplied_or_absent() {
    let (snap, man, node) = ([6u8; 12], [8u8; 12], [9u8; 8]);
    let mut mem = simple_repo(
        snap,
        man,
        node,
        &[TestChunk::Virtual(
            vec![0, 0],
            "https://data.example/a.bin".into(),
            0,
            4,
        )],
    );
    mem.insert("https://data.example/a.bin", vec![1, 2, 3, 4]);
    mem.insert(
        "config.yaml",
        b"virtual_chunk_containers:\n  - url_prefix: https://data.example/\n".to_vec(),
    );
    let backing = recording(mem);
    let snap_ref = snapshot_ref(&snap);
    let key = "grp/a/c/0/0";
    let fetched_config = |calls: &[Call]| calls.iter().any(|c| c.target() == "config.yaml");

    // Fetch (the default) reads the repository's file.
    backing.take_calls();
    let store = open(builder(&backing).version(snap_ref.clone())).unwrap();
    assert!(fetched_config(&backing.take_calls()));
    assert_eq!(get(&store, key).unwrap().unwrap(), vec![1, 2, 3, 4]);

    // Bytes replace the stored file without reading it.
    for (yaml, allowed) in [
        (
            &b"virtual_chunk_containers:\n  - url_prefix: https://data.example/\n"[..],
            true,
        ),
        (
            b"virtual_chunk_containers:\n  - url_prefix: https://other.example/\n",
            false,
        ),
        (b"virtual_chunk_containers: []\n", false),
        (b"", false), // undeclared -> Deny
    ] {
        let store = open(
            builder(&backing)
                .version(snap_ref.clone())
                .config_yaml(ConfigYaml::Bytes(yaml)),
        )
        .unwrap();
        assert!(!fetched_config(&backing.take_calls()));
        match get(&store, key) {
            Ok(got) => assert!(allowed && got == Some(vec![1, 2, 3, 4])),
            Err(e) => assert!(!allowed && e.kind() == ErrorKind::Forbidden, "{e:?}"),
        }
    }
    // Empty bytes are "undeclared", so EndpointPolicyOnly applies.
    let store = open(
        builder(&backing)
            .version(snap_ref.clone())
            .config_yaml(ConfigYaml::Bytes(b"# nothing here\n"))
            .undeclared_containers(UndeclaredContainers::EndpointPolicyOnly),
    )
    .unwrap();
    assert_eq!(get(&store, key).unwrap().unwrap(), vec![1, 2, 3, 4]);

    // Unreadable supplied bytes fail the open, attributed to config.yaml.
    for (yaml, kind) in [
        (
            &b"virtual_chunk_containers: [{url_prefix: https://data.example/}]\n"[..],
            ErrorKind::Unsupported,
        ),
        (b"\xff\xfe", ErrorKind::InvalidMetadata),
    ] {
        let err = open(
            builder(&backing)
                .version(snap_ref.clone())
                .config_yaml(ConfigYaml::Bytes(yaml)),
        )
        .unwrap_err();
        assert_eq!(err.kind(), kind);
        assert_eq!(err.key(), Some("config.yaml"));
    }

    // Absent ignores the stored file: undeclared, so Deny unless opted in.
    backing.take_calls();
    let store = open(
        builder(&backing)
            .version(snap_ref.clone())
            .config_yaml(ConfigYaml::Absent),
    )
    .unwrap();
    assert!(!fetched_config(&backing.take_calls()));
    assert_eq!(get(&store, key).unwrap_err().kind(), ErrorKind::Forbidden);
    let store = open(
        builder(&backing)
            .version(snap_ref)
            .config_yaml(ConfigYaml::Absent)
            .undeclared_containers(UndeclaredContainers::EndpointPolicyOnly),
    )
    .unwrap();
    assert_eq!(get(&store, key).unwrap().unwrap(), vec![1, 2, 3, 4]);
}

#[test]
fn config_manifest_cap_is_enforced_for_snapshots_and_manifests() {
    let (snap, man, node) = ([1u8; 12], [2u8; 12], [3u8; 8]);
    let mem = simple_repo(
        snap,
        man,
        node,
        &[TestChunk::Inline(vec![0, 0], vec![0x5A; 8192])],
    );
    let backing = Arc::new(mem);
    let open_with = |max: usize| {
        open(
            IcechunkStore::builder(Arc::clone(&backing))
                .version(snapshot_ref(&snap))
                .limits(ReadLimits::default().with_max_manifest_bytes(max)),
        )
    };
    let err = open_with(16).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");

    // A cap large enough for the snapshot but not for the (lazily loaded) manifest.
    let store = open_with(4096).unwrap();
    let err = get(&store, "grp/a/c/0/0").unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");
    let store = open_with(1 << 20).unwrap();
    assert_eq!(get(&store, "grp/a/c/0/0").unwrap().unwrap().len(), 8192);
}

#[test]
fn config_yaml_virtual_chunk_containers_are_parsed() {
    let declared =
        |list: &[&str]| VccPolicy::Declared(list.iter().map(|p| (*p).to_string()).collect());
    let ok = [
        (
            "virtual_chunk_containers:\n  - url_prefix: \"s3://a/\"\n  - url_prefix: 'https://b.example'\nother: 1\n",
            declared(&["s3://a/", "https://b.example"]),
        ),
        // Icechunk's mapping form (`name: {url_prefix, store}` in block style).
        (
            "virtual_chunk_containers:\n  s3:\n    name: s3\n    url_prefix: s3://bucket/\n    store: !s3_compatible\n      region: us-east-1\n  web:\n    url_prefix: https://web.example/data\n",
            declared(&["s3://bucket/", "https://web.example/data"]),
        ),
        // Comments, trailing comments, and `#` inside a quoted value.
        (
            "# repo config\nvirtual_chunk_containers: # containers\n  - url_prefix: s3://a/ # note\n  # inner comment\n  - url_prefix: \"s3://b/#x\" # trailing\n",
            declared(&["s3://a/", "s3://b/#x"]),
        ),
        // `prefix:` is accepted as an alias.
        (
            "virtual_chunk_containers:\n  - prefix: gs://c/\n",
            declared(&["gs://c/"]),
        ),
        // `url_prefix` keys outside the containers block are ignored.
        (
            "virtual_chunk_containers:\n  - url_prefix: s3://a/\nother:\n  - url_prefix: s3://evil/\n",
            declared(&["s3://a/"]),
        ),
        // Empty declarations deny every virtual target.
        ("virtual_chunk_containers: []\n", declared(&[])),
        ("virtual_chunk_containers: {}\n", declared(&[])),
        ("virtual_chunk_containers: [] # none\n", declared(&[])),
        ("virtual_chunk_containers: [ ]\n", declared(&[])),
        ("virtual_chunk_containers: {  }\n", declared(&[])),
        ("virtual_chunk_containers: ~\n", declared(&[])),
        ("virtual_chunk_containers: null\n", declared(&[])),
        ("virtual_chunk_containers:\nother: 1\n", declared(&[])),
        ("virtual_chunk_containers:\n", declared(&[])),
        // Nothing declared.
        ("other: 1\n", VccPolicy::Undeclared),
        ("", VccPolicy::Undeclared),
        (
            "# virtual_chunk_containers:\n#  - url_prefix: s3://a/\n",
            VccPolicy::Undeclared,
        ),
    ];
    for (yaml, expected) in ok {
        assert_eq!(parse_vcc_policy(yaml).unwrap(), expected, "{yaml:?}");
    }

    let errors = [
        // Flow-style non-empty collections cannot be read: fail closed, never "empty".
        (
            "virtual_chunk_containers: [{url_prefix: s3://a/}]\n",
            ErrorKind::Unsupported,
        ),
        (
            "virtual_chunk_containers: {s3: {url_prefix: s3://a/}}\n",
            ErrorKind::Unsupported,
        ),
        (
            "virtual_chunk_containers: [s3://a/]\n",
            ErrorKind::Unsupported,
        ),
        (
            "virtual_chunk_containers:\n  - {url_prefix: s3://a/}\n",
            ErrorKind::Unsupported,
        ),
        (
            "virtual_chunk_containers:\n  - url_prefix: [s3://a/]\n",
            ErrorKind::Unsupported,
        ),
        (
            "virtual_chunk_containers:\n  - url_prefix: *anchor\n",
            ErrorKind::Unsupported,
        ),
        // Quoting this scanner cannot interpret.
        (
            "virtual_chunk_containers:\n  - url_prefix: \"s3://a\n",
            ErrorKind::Unsupported,
        ),
        (
            "virtual_chunk_containers:\n  - url_prefix: \"s3://a\\\"b\"\n",
            ErrorKind::Unsupported,
        ),
        (
            "virtual_chunk_containers:\n  - url_prefix: \"s3://a\" trailing\n",
            ErrorKind::Unsupported,
        ),
        // An empty prefix would match nothing useful and is malformed.
        (
            "virtual_chunk_containers:\n  - url_prefix: \"\"\n",
            ErrorKind::InvalidMetadata,
        ),
        // Declaring the key twice is ambiguous.
        (
            "virtual_chunk_containers:\n  - url_prefix: s3://a/\nvirtual_chunk_containers: []\n",
            ErrorKind::InvalidMetadata,
        ),
    ];
    for (yaml, kind) in errors {
        let err = parse_vcc_policy(yaml).unwrap_err();
        assert_eq!(err.kind(), kind, "{yaml:?}: {err:?}");
    }

    // Declared prefixes match at clean boundaries end to end.
    let (snap, man, node) = ([6u8; 12], [8u8; 12], [9u8; 8]);
    let mut mem = simple_repo(
        snap,
        man,
        node,
        &[
            TestChunk::Virtual(vec![0, 0], "s3://bucket/a.bin".into(), 0, 4),
            TestChunk::Virtual(vec![0, 1], "s3://bucket-other/a.bin".into(), 0, 4),
            TestChunk::Virtual(vec![1, 0], "s3://bucket/%2e%2e/x.bin".into(), 0, 4),
        ],
    );
    mem.insert("s3://bucket/a.bin", vec![1, 2, 3, 4]);
    mem.insert("s3://bucket-other/a.bin", vec![5, 6, 7, 8]);
    mem.insert("s3://bucket/%2e%2e/x.bin", vec![5, 6, 7, 8]);
    mem.insert(
        "config.yaml",
        b"virtual_chunk_containers:\n  - url_prefix: s3://bucket\n".to_vec(),
    );
    let store = open(IcechunkStore::builder(Arc::new(mem)).version(snapshot_ref(&snap))).unwrap();
    assert_eq!(
        get(&store, "grp/a/c/0/0").unwrap().unwrap(),
        vec![1, 2, 3, 4]
    );
    for key in ["grp/a/c/0/1", "grp/a/c/1/0"] {
        assert_eq!(
            get(&store, key).unwrap_err().kind(),
            ErrorKind::Forbidden,
            "{key}"
        );
    }
}

#[test]
fn empty_virtual_chunk_containers_deny_all_virtual_targets() {
    let (snap, man, node) = ([6u8; 12], [8u8; 12], [9u8; 8]);
    let uri = "https://any.example/a.bin";
    for yaml in [
        "virtual_chunk_containers: []\n",
        "virtual_chunk_containers: {}\n",
        "virtual_chunk_containers:\n",
    ] {
        let mut mem = simple_repo(
            snap,
            man,
            node,
            &[TestChunk::Virtual(vec![0, 0], uri.into(), 0, 4)],
        );
        mem.insert("config.yaml", yaml.as_bytes().to_vec());
        mem.insert(uri, vec![1, 2, 3, 4]);
        let backing = recording(mem);
        // Even the most permissive builder settings cannot widen an explicit empty declaration.
        let store = open(
            builder(&backing)
                .version(snapshot_ref(&snap))
                .undeclared_containers(UndeclaredContainers::EndpointPolicyOnly)
                .endpoints(EndpointPolicy::default().remote_targets(RemoteTargets::Unrestricted)),
        )
        .unwrap();
        backing.take_calls();
        let forbidden = |r: Result<(), Error>| r.unwrap_err().kind() == ErrorKind::Forbidden;
        assert!(
            forbidden(get(&store, "grp/a/c/0/0").map(|_| ())),
            "{yaml:?}"
        );
        assert!(forbidden(get_many(&store, &["grp/a/c/0/0"]).map(|_| ())));
        assert!(forbidden(resolve_key(&store, "grp/a/c/0/0").map(|_| ())));
        let auth = EndpointPolicy::default()
            .authorize(Origin::Local, uri)
            .unwrap();
        assert!(forbidden(
            run(store.get_external_ranges(&auth, &[br(0, 4)])).map(|_| ())
        ));
        assert!(forbidden(
            run(store.get_external(&auth, GetOptions::default())).map(|_| ())
        ));
        let calls = backing.take_calls();
        assert!(!calls.iter().any(is_external), "{yaml:?}: {calls:?}");
    }
}

#[test]
fn caller_keys_naming_backing_objects_are_unknown_keys() {
    let (snap, man, node, cid) = ([6u8; 12], [8u8; 12], [9u8; 8], [0x55u8; 12]);
    let cid_s = encode_crockford(&cid);
    let chunk_key = format!("chunks/{cid_s}");
    let mut mem = simple_repo(snap, man, node, &[TestChunk::Native(vec![0, 0], cid, 2, 3)]);
    // A raw object (e.g. another array's chunk) that no manifest entry points at in full.
    mem.insert(chunk_key.clone(), b"abSECRETcd".to_vec());
    mem.insert("config.yaml", b"virtual_chunk_containers: []\n".to_vec());
    let backing = recording(mem);
    let store = open(builder(&backing).version(snapshot_ref(&snap))).unwrap();

    // Legitimate native read: exactly the manifest's slice.
    assert_eq!(get(&store, "grp/a/c/0/0").unwrap().unwrap(), b"SEC");
    assert_eq!(
        resolve_key(&store, "grp/a/c/0/0").unwrap(),
        Some(ChunkLocation::Store {
            key: Arc::from(chunk_key.as_str()),
            range: Some(br(2, 3)),
        })
    );
    backing.take_calls();

    // Keys naming backing objects, or the old sentinel shape, are holes and never reach the
    // backing store.
    for forged in [
        format!("__icechunk_native__/{cid_s}/0/10"),
        format!("__icechunk_native__/{cid_s}"),
        "__icechunk_native__/grp/a/c/1/1".to_string(),
        chunk_key.clone(),
        format!("/{chunk_key}"),
        format!("chunks/{cid_s}/c/0/0"),
        format!("grp/a/c/../../{chunk_key}"),
        format!("manifests/{}", encode_crockford(&man)),
        format!("snapshots/{}", encode_crockford(&snap)),
        "config.yaml".to_string(),
        "grp/a/c/1/1".to_string(),
    ] {
        assert_eq!(get(&store, &forged).unwrap(), None, "{forged}");
        assert_eq!(get_range(&store, &forged, 0, 2).unwrap(), None, "{forged}");
        assert_eq!(size(&store, &forged).unwrap(), None, "{forged}");
        assert_eq!(get_ranges(&store, &forged, &[br(0, 2)]).unwrap(), None);
        assert_eq!(get_many(&store, &[forged.as_str()]).unwrap(), vec![None]);
        assert_eq!(resolve_key(&store, &forged).unwrap(), None, "{forged}");
        let calls = backing.take_calls();
        assert!(!touches(&calls, "chunks/"), "{forged}: {calls:?}");
        assert!(!calls.iter().any(is_external), "{forged}: {calls:?}");
    }

    // The batch path reads the legitimate chunk as one ranged request.
    assert_eq!(
        get_many(&store, &["grp/a/c/0/0"]).unwrap(),
        vec![Some(b"SEC".to_vec())]
    );
    assert_eq!(
        backing.take_calls(),
        vec![Call::Ranges(chunk_key, vec![br(2, 3)])]
    );
}

// ============================================================================
// Ref resolution
// ============================================================================

#[test]
fn invalid_refs_are_rejected_at_construction_and_bad_ref_json_is_invalid_metadata() {
    // Path-traversing names cannot even be constructed.
    for bad in [
        "branch:../../etc",
        "branch:",
        "branch:a/../../b",
        "tag:v1/",
        "snapshot:snap%201",
        "snapshot:a/b",
    ] {
        assert_eq!(
            bad.parse::<IcechunkRef>().unwrap_err().kind(),
            ErrorKind::InvalidInput,
            "{bad}"
        );
    }

    // An explicit snapshot id resolves without I/O.
    let id = SnapshotId::new("1CECHNKREP0F1RSTCMT0").unwrap();
    let backing = recording(MemoryStore::new());
    let limits = ReadLimits::default();
    assert_eq!(
        run(IcechunkStore::resolve(
            &*backing,
            &IcechunkRef::Snapshot(id.clone()),
            &limits
        ))
        .unwrap(),
        id
    );
    assert_eq!(backing.call_count(), 0);

    // A ref object naming an invalid snapshot id is malformed repository metadata.
    for (key, version) in [
        ("refs/branch.main/ref.json", IcechunkRef::main()),
        (
            "refs/branch.dev/00000001.json",
            "branch:dev".parse().unwrap(),
        ),
        ("refs/tag.v1/ref.json", "tag:v1".parse().unwrap()),
    ] {
        for body in [
            r#"{"snapshot":"snap%201"}"#,
            r#"{"snapshot":"../../etc/passwd"}"#,
            r#"{"snapshot":"1cechnkrep0f1rstcmt0"}"#,
            r#"{"snapshot":42}"#,
            r#"{}"#,
            "not json",
        ] {
            let mut mem = MemoryStore::new();
            mem.insert(key, body.as_bytes().to_vec());
            let mem = Arc::new(mem);
            let err = run(IcechunkStore::resolve(&*mem, &version, &limits)).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidMetadata, "{key} {body}");
            assert_eq!(err.key(), Some(key), "{key} {body}");
            let err = open(IcechunkStore::builder(mem).version(version.clone())).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidMetadata, "{key} {body}");
        }
    }

    // A deleted tag is not found, even if its ref.json is still there.
    let snap_id = encode_crockford(&[1; 12]);
    let mut mem = MemoryStore::new();
    mem.insert(
        "refs/tag.v1/ref.json",
        format!(r#"{{"snapshot":"{snap_id}"}}"#).into_bytes(),
    );
    mem.insert("refs/tag.v1/ref.json.deleted", b"{}".to_vec());
    let err = run(IcechunkStore::resolve(
        &mem,
        &"tag:v1".parse().unwrap(),
        &limits,
    ))
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NotFound);

    // A snapshot object whose embedded id differs from the requested one is refused.
    let mut mem = MemoryStore::new();
    mem.insert(
        format!("snapshots/{snap_id}"),
        simple_snapshot([2; 12], [3; 12], [4; 8]),
    );
    let err =
        open(IcechunkStore::builder(Arc::new(mem)).version(snapshot_ref(&[1; 12]))).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidMetadata);
    // A missing snapshot object is NotFound.
    let err =
        open(IcechunkStore::builder(Arc::new(MemoryStore::new())).version(snapshot_ref(&[1; 12])))
            .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NotFound);
}

/// A remote store that cannot list (or whose listing is unsupported), recording every `get`.
struct NoListStore {
    mem: MemoryStore,
    list_error: Option<ErrorKind>,
    gets: Mutex<Vec<String>>,
}

impl NoListStore {
    fn new(mem: MemoryStore, list_error: Option<ErrorKind>) -> Self {
        Self {
            mem,
            list_error,
            gets: Mutex::new(Vec::new()),
        }
    }

    fn gets(&self) -> Vec<String> {
        self.gets.lock().unwrap().clone()
    }
}

impl Store for NoListStore {
    fn get<'a>(
        &'a self,
        key: &'a str,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        self.gets.lock().unwrap().push(key.to_string());
        self.mem.get(key, opts)
    }

    fn origin(&self) -> Origin {
        Origin::Remote
    }

    fn list_dir<'a>(
        &'a self,
        _prefix: &'a str,
    ) -> impl Future<Output = Result<Option<Vec<String>>, Error>> + MaybeSend {
        let res = match self.list_error {
            None => Ok(None),
            Some(kind) => Err(Error::new(kind, "listing failed")),
        };
        std::future::ready(res)
    }
}

#[test]
fn default_ref_fetches_repo_at_most_once_when_unresolvable() {
    let limits = ReadLimits::default();
    // 1. v2 `repo` file with only a "dev" branch: `main` is missing in an authoritative v2 repo,
    //    so it must return NotFound (never Unsupported, and never touching v1 `refs/`), with
    //    exactly one `repo` read on both unlistable and listable stores.
    let mut mem = MemoryStore::new();
    mem.insert("repo", build_icechunk_repo_v2(&[[1u8; 12]], &[("dev", 0)]));

    for list_error in [None, Some(ErrorKind::Unsupported), Some(ErrorKind::Backend)] {
        let store = NoListStore::new(mem.clone(), list_error);
        let err = run(IcechunkStore::resolve(
            &store,
            &IcechunkRef::main(),
            &limits,
        ))
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::NotFound, "{err:?}");
        assert_eq!(store.gets(), vec!["repo".to_string()]);
    }

    let listing = recording(mem.clone());
    let err = run(IcechunkStore::resolve(
        &*listing,
        &IcechunkRef::main(),
        &limits,
    ))
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NotFound, "{err:?}");
    assert_eq!(listing.take_calls(), vec![Call::Get("repo".into(), None)]);

    // When the repo object does name the branch, the unlistable store resolves through it.
    let store = NoListStore::new(mem, None);
    assert_eq!(
        run(IcechunkStore::resolve(
            &store,
            &"branch:dev".parse().unwrap(),
            &limits
        ))
        .unwrap()
        .as_str(),
        encode_crockford(&[1u8; 12])
    );
    assert_eq!(store.gets(), vec!["repo".to_string()]);

    // 2. Pure v1 repo (no `repo` object): an unlistable store returns Unsupported after probing
    //    `repo` and `refs/branch.main/ref.json`, and non-Unsupported listing errors propagate.
    let empty_v1 = MemoryStore::new();
    for list_error in [None, Some(ErrorKind::Unsupported)] {
        let store = NoListStore::new(empty_v1.clone(), list_error);
        let err = run(IcechunkStore::resolve(
            &store,
            &IcechunkRef::main(),
            &limits,
        ))
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Unsupported, "{err:?}");
        assert_eq!(
            store.gets(),
            vec!["repo".to_string(), "refs/branch.main/ref.json".to_string()]
        );
    }
    let store = NoListStore::new(empty_v1.clone(), Some(ErrorKind::Backend));
    let err = run(IcechunkStore::resolve(
        &store,
        &IcechunkRef::main(),
        &limits,
    ))
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Backend);
    assert_eq!(
        store.gets(),
        vec!["repo".to_string(), "refs/branch.main/ref.json".to_string()]
    );

    let listing_v1 = recording(empty_v1);
    let err = run(IcechunkStore::resolve(
        &*listing_v1,
        &IcechunkRef::main(),
        &limits,
    ))
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NotFound, "{err:?}");
    assert_eq!(
        listing_v1.take_calls(),
        vec![
            Call::Get("repo".into(), None),
            Call::Get("refs/branch.main/ref.json".into(), None),
            Call::List("refs/branch.main".into()),
        ]
    );
}

// ============================================================================
// Listing, hierarchy discovery and batches
// ============================================================================

#[test]
fn list_dir_and_hierarchy_open_agree_with_the_snapshot_hierarchy() {
    let snap = [7u8; 12];
    let array = |id: u8, path: &str| TestArraySpec {
        node_id: [id; 8],
        path: path.into(),
        zarr_json: simple_array_json(),
        shape: vec![(2, 2), (2, 2)],
        dim_names: vec!["y".into(), "x".into()],
        manifests: vec![],
    };
    let raw = build_snapshot_with_groups(
        snap,
        &[
            ("/", br#"{"attributes":{"title":"root"}}"#),
            ("/grp", br#"{"attributes":{"kind":"group"}}"#),
            ("/grp/sub", b""),
        ],
        &[
            array(1, "/grp/a"),
            array(2, "/grp/sub/b"),
            array(3, "/temp"),
        ],
    );
    let mut mem = MemoryStore::new();
    mem.insert(format!("snapshots/{}", encode_crockford(&snap)), raw);
    let store = open(IcechunkStore::builder(Arc::new(mem)).version(snapshot_ref(&snap))).unwrap();

    let list = |prefix: &str| run(store.list_dir(prefix)).unwrap().unwrap();
    assert_eq!(list(""), vec!["grp", "temp", "zarr.json"]);
    assert_eq!(list("/"), list(""));
    assert_eq!(list("grp"), vec!["a", "sub", "zarr.json"]);
    assert_eq!(list("/grp/"), list("grp"));
    assert_eq!(list("grp/sub"), vec!["b", "zarr.json"]);
    assert_eq!(list("grp/a"), vec!["zarr.json"]);
    assert_eq!(list("temp"), vec!["zarr.json"]);
    assert!(list("nope").is_empty());
    assert!(list("gr").is_empty());

    let own = store.hierarchy();
    assert_eq!(own.version(), ZarrVersion::V3);
    assert_eq!(own.discovery(), Discovery::Consolidated);
    let keys: Vec<&str> = own.nodes().keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        vec!["", "grp", "grp/a", "grp/sub", "grp/sub/b", "temp"]
    );
    assert_eq!(own.group("grp").unwrap().attributes["kind"], "group");

    // Walking the store's synthesized metadata finds the same nodes.
    let walked = run(ZarrHierarchy::open(&store, &ReadLimits::default())).unwrap();
    assert_eq!(walked.version(), ZarrVersion::V3);
    assert_eq!(walked.discovery(), Discovery::Listed);
    assert!(walked.unlistable_groups().is_empty());
    assert_eq!(walked.nodes(), own.nodes());
}

#[test]
fn list_dir_includes_manifest_chunks_lazily_across_encodings() {
    let (snap, man_a, man_b, man_dot, man_v2) = (
        [0x17u8; 12],
        [0x21u8; 12],
        [0x22u8; 12],
        [0x23u8; 12],
        [0x24u8; 12],
    );
    let (node_slash, node_dot, node_v2) = ([1u8; 8], [2u8; 8], [3u8; 8]);

    let make_arr_json = |enc: serde_json::Value| {
        serde_json::to_vec(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 2],
            "data_type": "uint8",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [1, 1] } },
            "chunk_key_encoding": enc,
            "codecs": [{"name": "bytes"}],
            "fill_value": 0
        }))
        .unwrap()
    };

    let mut mem = MemoryStore::new();
    mem.insert(
        format!("snapshots/{}", encode_crockford(&snap)),
        build_test_snapshot(
            snap,
            br#"{"attributes":{}}"#,
            &[
                TestArraySpec {
                    node_id: node_slash,
                    path: "/grp/slash".into(),
                    zarr_json: make_arr_json(
                        serde_json::json!({"name": "default", "configuration": {"separator": "/"}}),
                    ),
                    shape: vec![(4, 4), (2, 2)],
                    dim_names: vec!["y".into(), "x".into()],
                    manifests: vec![(man_a, vec![(0, 2), (0, 2)]), (man_b, vec![(2, 4), (0, 2)])],
                },
                TestArraySpec {
                    node_id: node_dot,
                    path: "/grp/dot".into(),
                    zarr_json: make_arr_json(
                        serde_json::json!({"name": "default", "configuration": {"separator": "."}}),
                    ),
                    shape: vec![(4, 4), (2, 2)],
                    dim_names: vec!["y".into(), "x".into()],
                    manifests: vec![(man_dot, vec![(0, 4), (0, 2)])],
                },
                TestArraySpec {
                    node_id: node_v2,
                    path: "/grp/v2slash".into(),
                    zarr_json: make_arr_json(
                        serde_json::json!({"name": "v2", "configuration": {"separator": "/"}}),
                    ),
                    shape: vec![(4, 4), (2, 2)],
                    dim_names: vec!["y".into(), "x".into()],
                    manifests: vec![(man_v2, vec![(0, 4), (0, 2)])],
                },
            ],
        ),
    );
    mem.insert(
        format!("manifests/{}", encode_crockford(&man_a)),
        build_icechunk_manifest(
            man_a,
            &[(
                node_slash,
                &[
                    TestChunk::Inline(vec![0, 1], vec![1]),
                    TestChunk::Inline(vec![1, 0], vec![2]),
                ],
            )],
        ),
    );
    mem.insert(
        format!("manifests/{}", encode_crockford(&man_b)),
        build_icechunk_manifest(
            man_b,
            &[(node_slash, &[TestChunk::Inline(vec![3, 1], vec![3])])],
        ),
    );
    mem.insert(
        format!("manifests/{}", encode_crockford(&man_dot)),
        build_icechunk_manifest(
            man_dot,
            &[(
                node_dot,
                &[
                    TestChunk::Inline(vec![0, 0], vec![4]),
                    TestChunk::Inline(vec![2, 1], vec![5]),
                ],
            )],
        ),
    );
    mem.insert(
        format!("manifests/{}", encode_crockford(&man_v2)),
        build_icechunk_manifest(
            man_v2,
            &[(
                node_v2,
                &[
                    TestChunk::Inline(vec![0, 1], vec![6]),
                    TestChunk::Inline(vec![2, 0], vec![7]),
                ],
            )],
        ),
    );

    let backing = recording(mem);
    let store = open(builder(&backing).version(snapshot_ref(&snap))).unwrap();
    let list = |prefix: &str| run(store.list_dir(prefix)).unwrap().unwrap();

    // Group listings do not load any manifests.
    let calls_after_open = backing.call_count();
    assert_eq!(list(""), vec!["grp", "zarr.json"]);
    assert_eq!(list("grp"), vec!["dot", "slash", "v2slash"]);
    assert_eq!(backing.call_count(), calls_after_open);

    // Listing Default '/' array root only checks until a chunk is found (1 manifest, not 2).
    assert_eq!(list("grp/slash"), vec!["c", "zarr.json"]);
    assert_eq!(backing.call_count(), calls_after_open + 1);

    // Listing a coordinate prefix prunes manifests by extent (only man_a covers y=0, already cached).
    assert_eq!(list("grp/slash/c/0"), vec!["1"]);
    assert_eq!(backing.call_count(), calls_after_open + 1);

    // Listing a leaf chunk returns empty.
    assert!(list("grp/slash/c/0/1").is_empty());

    // Listing grp/slash/c loads man_b too and merges coordinates from both manifests.
    assert_eq!(list("grp/slash/c"), vec!["0", "1", "3"]);
    assert_eq!(list("grp/slash/c/3"), vec!["1"]);

    // Default '.' encoding puts chunk leaves directly under the array.
    assert_eq!(list("grp/dot"), vec!["c.0.0", "c.2.1", "zarr.json"]);

    // V2 '/' encoding puts coordinate directories directly under the array.
    assert_eq!(list("grp/v2slash"), vec!["0", "2", "zarr.json"]);
    assert_eq!(list("grp/v2slash/0"), vec!["1"]);
    assert_eq!(list("grp/v2slash/2"), vec!["0"]);
}

#[test]
fn get_many_agrees_with_get_and_coalesces_reads_per_object() {
    let (snap, man, node) = ([6u8; 12], [8u8; 12], [9u8; 8]);
    let (cid_a, cid_b) = ([0xA0u8; 12], [0xB0u8; 12]);
    let key_a = format!("chunks/{}", encode_crockford(&cid_a));
    let key_b = format!("chunks/{}", encode_crockford(&cid_b));
    let (v1, v2) = ("https://data.example/v1.bin", "https://data.example/v2.bin");
    let zarr_json = serde_json::to_vec(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [3, 3],
        "data_type": "uint8",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [1, 1] } },
        "codecs": [{"name": "bytes"}],
        "fill_value": 0
    }))
    .unwrap();
    let mut mem = MemoryStore::new();
    mem.insert(
        format!("snapshots/{}", encode_crockford(&snap)),
        build_test_snapshot(
            snap,
            br#"{"attributes":{}}"#,
            &[TestArraySpec {
                node_id: node,
                path: "/grp/a".into(),
                zarr_json,
                shape: vec![(3, 3), (3, 3)],
                dim_names: vec!["y".into(), "x".into()],
                manifests: vec![(man, vec![(0, 3), (0, 3)])],
            }],
        ),
    );
    mem.insert(
        format!("manifests/{}", encode_crockford(&man)),
        build_icechunk_manifest(
            man,
            &[(
                node,
                &[
                    TestChunk::Inline(vec![0, 0], vec![1, 2, 3]),
                    TestChunk::Native(vec![0, 1], cid_a, 0, 3),
                    TestChunk::Native(vec![0, 2], cid_a, 5, 3),
                    TestChunk::Native(vec![1, 0], cid_b, 2, 2),
                    TestChunk::Virtual(vec![1, 1], v1.into(), 1, 4),
                    TestChunk::Virtual(vec![1, 2], v1.into(), 6, 2),
                    TestChunk::Virtual(vec![2, 0], v2.into(), 0, 3),
                    // [2, 1] is a hole.
                    TestChunk::Native(vec![2, 2], cid_a, 3, 0),
                ],
            )],
        ),
    );
    mem.insert(key_a.clone(), b"abcdefghij".to_vec());
    mem.insert(key_b.clone(), b"0123".to_vec());
    mem.insert(v1, b"VWXYZvwxyz".to_vec());
    mem.insert(v2, b"pqr".to_vec());
    mem.insert(
        "config.yaml",
        b"virtual_chunk_containers:\n  - url_prefix: https://data.example/\n".to_vec(),
    );
    let backing = recording(mem);
    let store = open(builder(&backing).version(snapshot_ref(&snap))).unwrap();

    let keys = [
        "grp/a/c/0/0",
        "grp/a/c/0/1",
        "grp/a/c/0/2",
        "grp/a/c/1/0",
        "grp/a/c/1/1",
        "grp/a/c/1/2",
        "grp/a/c/2/0",
        "grp/a/c/2/1",
        "grp/a/c/2/2",
        "grp/a/zarr.json",
        "grp/a/c/9/9",
        "nope/c/0/0",
    ];
    // A fresh store: one manifest read for the whole batch, one `get_ranges` per chunk object,
    // one `get_external_ranges` per virtual target, nothing for inline chunks, holes or empty
    // slices.
    backing.take_calls();
    let batch = get_many(&store, &keys).unwrap();
    let mut calls = backing.take_calls();
    calls.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
    let mut expected = vec![
        Call::Get(format!("manifests/{}", encode_crockford(&man)), None),
        Call::Ranges(key_a.clone(), vec![br(0, 3), br(5, 3)]),
        Call::Ranges(key_b.clone(), vec![br(2, 2)]),
        Call::ExternalRanges(v1.into(), vec![br(1, 4), br(6, 2)]),
        Call::ExternalRanges(v2.into(), vec![br(0, 3)]),
    ];
    expected.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
    assert_eq!(calls, expected);

    let expected_bytes: Vec<Option<&[u8]>> = vec![
        Some(&[1, 2, 3]),
        Some(b"abc"),
        Some(b"fgh"),
        Some(b"23"),
        Some(b"WXYZ"),
        Some(b"wx"),
        Some(b"pqr"),
        None,
        Some(b""),
    ];
    for (i, want) in expected_bytes.iter().enumerate() {
        assert_eq!(batch[i].as_deref(), *want, "{}", keys[i]);
    }
    assert_eq!(batch[10], None);
    assert_eq!(batch[11], None);
    // get_many agrees with get, key by key.
    for (key, got) in keys.iter().zip(&batch) {
        assert_eq!(&get(&store, key).unwrap(), got, "{key}");
    }
    // ... and with itself on a warm cache.
    assert_eq!(get_many(&store, &keys).unwrap(), batch);
    assert!(get_many(&store, &[]).unwrap().is_empty());

    // Every authorization and cap check precedes the first chunk read.
    let narrow = open(
        builder(&backing)
            .version(snapshot_ref(&snap))
            .endpoints(prefixes(&["https://data.example/v1.bin"])),
    )
    .unwrap();
    backing.take_calls();
    let err = get_many(&narrow, &["grp/a/c/0/1", "grp/a/c/1/1", "grp/a/c/2/0"]).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Forbidden);
    let calls = backing.take_calls();
    assert!(
        !touches(&calls, "chunks/") && !calls.iter().any(is_external),
        "{calls:?}"
    );
    let capped = open(
        builder(&backing)
            .version(snapshot_ref(&snap))
            .limits(ReadLimits::default().with_max_chunk_bytes(3)),
    )
    .unwrap();
    backing.take_calls();
    let err = get_many(&capped, &["grp/a/c/0/1", "grp/a/c/1/1"]).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    let calls = backing.take_calls();
    assert!(
        !touches(&calls, "chunks/") && !calls.iter().any(is_external),
        "{calls:?}"
    );
}

#[test]
fn manifest_interns_duplicate_virtual_chunk_uris() {
    let node_id = [7u8; 8];
    let uri = "https://cdn.example/shared.nc".to_string();
    let raw = build_test_manifest(
        [8u8; 12],
        node_id,
        &[
            TestChunk::Virtual(vec![0, 0], uri.clone(), 0, 16),
            TestChunk::Virtual(vec![0, 1], uri.clone(), 16, 16),
            TestChunk::Virtual(vec![1, 0], "https://cdn.example/other.nc".into(), 0, 8),
        ],
    );
    let parsed = parse_manifest_bytes(&raw, 1 << 20).unwrap();
    let chunks = &parsed.chunks[&node_id];
    let (
        DecodedChunkRef::Virtual {
            location: Ok(a), ..
        },
        DecodedChunkRef::Virtual {
            location: Ok(b), ..
        },
    ) = (&chunks[[0u32, 0].as_slice()], &chunks[[0u32, 1].as_slice()])
    else {
        panic!("expected virtual chunk refs");
    };
    let DecodedChunkRef::Virtual {
        location: Ok(c), ..
    } = &chunks[[1u32, 0].as_slice()]
    else {
        panic!("expected virtual chunk ref");
    };
    assert!(Arc::ptr_eq(a, b), "identical URIs should share one Arc");
    assert!(!Arc::ptr_eq(a, c));
}

#[test]
fn aliased_inline_chunks_share_one_buffer() {
    let node_id = [9u8; 8];
    let payload = Arc::new(vec![0xABu8; 1 << 20]);
    let n = 2000u32;
    let chunks: Vec<TestChunk> = (0..n)
        .map(|i| TestChunk::InlineShared(vec![0, i], Arc::clone(&payload)))
        .collect();
    let raw = build_test_manifest([10u8; 12], node_id, &chunks);
    let parsed = parse_manifest_bytes(&raw, 4 << 20).unwrap();
    let map = &parsed.chunks[&node_id];
    assert_eq!(map.len(), n as usize);
    let mut ptrs = std::collections::HashSet::new();
    for c in map.values() {
        let DecodedChunkRef::Inline(b) = c else {
            panic!("expected inline chunk ref");
        };
        assert_eq!(b.len(), 1 << 20);
        ptrs.insert(b.as_ptr() as usize);
    }
    // Every aliased chunk points at the same bytes: no per-chunk copy (2000 x 1 MiB = 2 GiB).
    assert_eq!(ptrs.len(), 1);
}

#[test]
fn manifest_interns_duplicate_etags() {
    let node_id = [4u8; 8];
    let uri = "https://cdn.example/e.nc";
    let mut fb = FbBuilder::new();
    let id = [3u8; 12];
    let crefs: Vec<usize> = (0..3u32)
        .map(|i| {
            let ip = fb.push_u32_vec(&[0, i]);
            let lp = fb.push_str(uri);
            let ep = fb.push_str("\"abc123\"");
            fb.push_table(
                8,
                &[
                    (0, FbField::Offset(ip)),
                    (2, FbField::U64(0)),
                    (3, FbField::U64(4)),
                    (5, FbField::Offset(lp)),
                    (6, FbField::Offset(ep)),
                ],
            )
        })
        .collect();
    let cv = fb.push_offset_vec(&crefs);
    let at = fb.push_table(
        2,
        &[(0, FbField::Inline(&node_id)), (1, FbField::Offset(cv))],
    );
    let av = fb.push_offset_vec(&[at]);
    let root = fb.push_table(2, &[(0, FbField::Inline(&id)), (1, FbField::Offset(av))]);
    let raw = crate::fixture::wrap_icechunk_binary(FILE_TYPE_MANIFEST, true, &fb.finish(root));
    let parsed = parse_manifest_bytes(&raw, 1 << 20).unwrap();
    let chunks = &parsed.chunks[&node_id];
    let etag = |i: u32| match &chunks[[0u32, i].as_slice()] {
        DecodedChunkRef::Virtual {
            checksum: Some(ChunkValidator::Etag(e)),
            ..
        } => Arc::clone(e),
        other => panic!("unexpected {other:?}"),
    };
    assert!(Arc::ptr_eq(&etag(0), &etag(1)) && Arc::ptr_eq(&etag(1), &etag(2)));
}

#[test]
fn icechunk_id_traits_ref_constructors_and_zero_manifest_cache() {
    use std::borrow::Borrow;
    use std::collections::HashSet;

    let name = RefName::try_from("dev").unwrap();
    assert_eq!(name.as_ref(), "dev");
    let nb: &str = name.borrow();
    assert_eq!(nb, "dev");
    assert_eq!(RefName::try_from(String::from("dev")).unwrap(), name);
    let mut names = HashSet::new();
    names.insert(name);
    assert!(names.contains("dev"));

    let id = SnapshotId::from_bytes([0u8; 12]);
    assert_eq!(id.as_str(), "00000000000000000000");
    assert_eq!(SnapshotId::from([0u8; 12]), id);
    assert_eq!(SnapshotId::try_from(id.as_str()).unwrap(), id);
    assert_eq!(SnapshotId::try_from(id.to_string()).unwrap(), id);
    assert_eq!(id.as_ref(), "00000000000000000000");
    let idb: &str = id.borrow();
    assert_eq!(idb, "00000000000000000000");

    assert_eq!(
        IcechunkRef::branch("dev").unwrap().to_string(),
        "branch:dev"
    );
    assert_eq!(IcechunkRef::tag("v1").unwrap().to_string(), "tag:v1");
    assert_eq!(
        IcechunkRef::snapshot(id.as_str()).unwrap(),
        IcechunkRef::from(id.clone())
    );
    assert_eq!(
        IcechunkRef::try_from("tag:v1").unwrap(),
        IcechunkRef::tag("v1").unwrap()
    );
    assert_eq!(
        IcechunkRef::try_from(String::from("branch:main")).unwrap(),
        IcechunkRef::main()
    );

    let (snap, man, node) = ([11u8; 12], [12u8; 12], [13u8; 8]);
    let mem = simple_repo(snap, man, node, &[TestChunk::Inline(vec![0, 0], vec![42])]);
    let store = open(
        IcechunkStore::builder(mem)
            .version(IcechunkRef::from(SnapshotId::from_bytes(snap)))
            .limits(ReadLimits::default().with_max_cached_manifests(0)),
    )
    .unwrap();
    assert_eq!(get(&store, "grp/a/c/0/0").unwrap(), Some(vec![42]));
}

#[test]
fn array_named_c_resolves_its_chunks() {
    let snap_id = [21u8; 12];
    let man_1d = [22u8; 12];
    let man_0d = [23u8; 12];
    let node_1d = [0xC1u8; 8];
    let node_0d = [0xC0u8; 8];

    let array_1d_json = serde_json::to_vec(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [8],
        "data_type": "uint8",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [4] } },
        "codecs": [{"name": "bytes"}],
        "fill_value": 0
    }))
    .unwrap();
    let array_0d_json = serde_json::to_vec(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [],
        "data_type": "uint8",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [] } },
        "codecs": [{"name": "bytes"}],
        "fill_value": 0
    }))
    .unwrap();

    let snapshot = build_test_snapshot(
        snap_id,
        br#"{"attributes":{}}"#,
        &[
            TestArraySpec {
                node_id: node_1d,
                path: "/c".into(),
                zarr_json: array_1d_json,
                shape: vec![(8, 2)],
                dim_names: vec!["x".into()],
                manifests: vec![(man_1d, vec![(0, 2)])],
            },
            TestArraySpec {
                node_id: node_0d,
                path: "/grp/c".into(),
                zarr_json: array_0d_json,
                shape: vec![],
                dim_names: vec![],
                manifests: vec![(man_0d, vec![])],
            },
        ],
    );
    let m1 = build_test_manifest(
        man_1d,
        node_1d,
        &[
            TestChunk::Inline(vec![0], b"chunk-0".to_vec()),
            TestChunk::Inline(vec![1], b"chunk-1".to_vec()),
        ],
    );
    let m0 = build_test_manifest(
        man_0d,
        node_0d,
        &[TestChunk::Inline(vec![], b"scalar-c".to_vec())],
    );

    let mut backing = MemoryStore::new();
    backing.insert(
        format!("snapshots/{}", encode_crockford(&snap_id)),
        snapshot,
    );
    backing.insert(format!("manifests/{}", encode_crockford(&man_1d)), m1);
    backing.insert(format!("manifests/{}", encode_crockford(&man_0d)), m0);

    let store =
        open(IcechunkStore::builder(Arc::new(backing)).version(snapshot_ref(&snap_id))).unwrap();

    assert_eq!(get(&store, "c/c/0").unwrap(), Some(b"chunk-0".to_vec()));
    assert_eq!(get(&store, "/c/c/1").unwrap(), Some(b"chunk-1".to_vec()));
    assert_eq!(get(&store, "c/c/2").unwrap(), None);
    assert_eq!(get(&store, "grp/c/c").unwrap(), Some(b"scalar-c".to_vec()));
}

#[test]
fn chunk_reads_follow_declared_chunk_key_encoding() {
    let snap_id = [31u8; 12];
    let man_dot = [32u8; 12];
    let man_v2_dot = [33u8; 12];
    let man_v2_slash = [34u8; 12];
    let man_v2_scalar = [35u8; 12];
    let node_dot = [0xD1u8; 8];
    let node_v2_dot = [0xD2u8; 8];
    let node_v2_slash = [0xD3u8; 8];
    let node_v2_scalar = [0xD4u8; 8];

    let encoding_json = |enc: serde_json::Value| {
        serde_json::to_vec(&serde_json::json!({
            "data_type": "int16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 3]}},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "fill_value": -9,
            "chunk_key_encoding": enc,
        }))
        .unwrap()
    };

    let snapshot = build_test_snapshot(
        snap_id,
        br#"{"attributes":{}}"#,
        &[
            TestArraySpec {
                node_id: node_dot,
                path: "/temp".into(),
                zarr_json: encoding_json(serde_json::json!({
                    "name": "default",
                    "configuration": {"separator": "."}
                })),
                shape: vec![(4, 2), (6, 2)],
                dim_names: vec!["lat".into(), "lon".into()],
                manifests: vec![(man_dot, vec![(0, 2), (0, 2)])],
            },
            TestArraySpec {
                node_id: node_v2_dot,
                path: "/v2dot".into(),
                zarr_json: encoding_json(serde_json::json!({
                    "name": "v2",
                    "configuration": {"separator": "."}
                })),
                shape: vec![(4, 2), (6, 2)],
                dim_names: vec!["lat".into(), "lon".into()],
                manifests: vec![(man_v2_dot, vec![(0, 2), (0, 2)])],
            },
            TestArraySpec {
                node_id: node_v2_slash,
                path: "/v2slash".into(),
                zarr_json: encoding_json(serde_json::json!({
                    "name": "v2",
                    "configuration": {"separator": "/"}
                })),
                shape: vec![(4, 2), (6, 2)],
                dim_names: vec!["lat".into(), "lon".into()],
                manifests: vec![(man_v2_slash, vec![(0, 2), (0, 2)])],
            },
            TestArraySpec {
                node_id: node_v2_scalar,
                path: "/v2scalar".into(),
                zarr_json: serde_json::to_vec(&serde_json::json!({
                    "shape": [],
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
                    "data_type": "int16",
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "fill_value": -9,
                    "chunk_key_encoding": {
                        "name": "v2",
                        "configuration": {"separator": "."}
                    },
                }))
                .unwrap(),
                shape: vec![],
                dim_names: vec![],
                manifests: vec![(man_v2_scalar, vec![])],
            },
        ],
    );

    let mut backing = MemoryStore::new();
    backing.insert(
        format!("snapshots/{}", encode_crockford(&snap_id)),
        snapshot,
    );
    backing.insert(
        format!("manifests/{}", encode_crockford(&man_dot)),
        build_test_manifest(
            man_dot,
            node_dot,
            &[
                TestChunk::Inline(vec![0, 0], b"dot-0-0".to_vec()),
                TestChunk::Inline(vec![1, 0], b"dot-1-0".to_vec()),
            ],
        ),
    );
    backing.insert(
        format!("manifests/{}", encode_crockford(&man_v2_dot)),
        build_test_manifest(
            man_v2_dot,
            node_v2_dot,
            &[TestChunk::Inline(vec![0, 1], b"v2dot-0-1".to_vec())],
        ),
    );
    backing.insert(
        format!("manifests/{}", encode_crockford(&man_v2_slash)),
        build_test_manifest(
            man_v2_slash,
            node_v2_slash,
            &[TestChunk::Inline(vec![1, 1], b"v2slash-1-1".to_vec())],
        ),
    );
    backing.insert(
        format!("manifests/{}", encode_crockford(&man_v2_scalar)),
        build_test_manifest(
            man_v2_scalar,
            node_v2_scalar,
            &[TestChunk::Inline(vec![], b"v2scalar".to_vec())],
        ),
    );

    let store =
        open(IcechunkStore::builder(Arc::new(backing)).version(snapshot_ref(&snap_id))).unwrap();

    let mut out = Vec::new();
    for path in ["temp", "v2dot", "v2slash"] {
        let coords = [[0, 0], [1, 0], [0, 1], [1, 1]];
        run(store.resolve_coords_batch(path, &coords, &mut out)).unwrap();
        for (c, loc) in coords.iter().zip(&out) {
            let key = store
                .hierarchy()
                .chunk_key(path, &c.map(|v| v as usize))
                .unwrap();
            assert_eq!(*loc, resolve_key(&store, &key).unwrap());
        }
    }
    run(store.resolve_coords_batch("v2scalar", &[[]], &mut out)).unwrap();
    assert_eq!(out, [resolve_key(&store, "v2scalar/0").unwrap()]);

    // Key generated by the store's own published metadata must resolve to the stored chunk.
    let temp_meta = store.hierarchy().array("temp").unwrap();
    let key_00 = format!("temp/{}", temp_meta.chunk_key.key(&[0, 0]));
    assert_eq!(key_00, "temp/c.0.0");
    assert_eq!(get(&store, &key_00).unwrap(), Some(b"dot-0-0".to_vec()));
    assert_eq!(
        get(&store, "temp/c.1.0").unwrap(),
        Some(b"dot-1-0".to_vec())
    );
    // Mismatched separator must not resolve.
    assert_eq!(get(&store, "temp/c/0/0").unwrap(), None);

    assert_eq!(
        get(&store, "v2dot/0.1").unwrap(),
        Some(b"v2dot-0-1".to_vec())
    );
    assert_eq!(get(&store, "v2dot/0/1").unwrap(), None);
    assert_eq!(
        get(&store, "v2slash/1/1").unwrap(),
        Some(b"v2slash-1-1".to_vec())
    );
    assert_eq!(get(&store, "v2slash/1.1").unwrap(), None);
    assert_eq!(
        get(&store, "v2scalar/0").unwrap(),
        Some(b"v2scalar".to_vec())
    );
}

#[test]
fn load_manifest_rejects_mismatched_embedded_id_and_does_not_cache() {
    let snap_id = [11u8; 12];
    let expected_manifest_id = [22u8; 12];
    let wrong_manifest_id = [33u8; 12];
    let node_id = [44u8; 8];

    let expected_mid_str = encode_crockford(&expected_manifest_id);
    let mkey = format!("manifests/{expected_mid_str}");

    let mut backing = MemoryStore::new();
    backing.insert(
        format!("snapshots/{}", encode_crockford(&snap_id)),
        build_test_snapshot(
            snap_id,
            b"{}",
            &[TestArraySpec {
                node_id,
                path: "/a".into(),
                zarr_json: br#"{"zarr_format":3,"node_type":"array","shape":[4],"data_type":"uint8","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0,"codecs":[{"name":"bytes"}]}"#.to_vec(),
                shape: vec![(4, 4)],
                dim_names: vec!["x".into()],
                manifests: vec![(expected_manifest_id, vec![(0, 1)])],
            }],
        ),
    );
    // Store a valid manifest whose embedded ID is `wrong_manifest_id` under `manifests/<expected>`.
    backing.insert(
        mkey.clone(),
        build_test_manifest(
            wrong_manifest_id,
            node_id,
            &[TestChunk::Inline(vec![0], b"wrong".to_vec())],
        ),
    );

    let store =
        open(IcechunkStore::builder(Arc::new(backing)).version(snapshot_ref(&snap_id))).unwrap();
    let err = get(&store, "a/c/0").expect_err("mismatched manifest id must fail");
    assert_eq!(err.kind(), crate::ErrorKind::InvalidMetadata);
    assert_eq!(err.key(), Some(mkey.as_str()));
    let wrong_mid_str = encode_crockford(&wrong_manifest_id);
    assert!(
        err.to_string().contains(&expected_mid_str) && err.to_string().contains(&wrong_mid_str),
        "unexpected error: {err}"
    );
    assert!(
        store
            .manifests
            .lock()
            .unwrap()
            .get(&expected_mid_str)
            .is_none(),
        "mismatched manifest must never enter the cache"
    );
}

#[test]
fn parse_vcc_from_flexbuffer_rejects_malformed_inputs_without_panicking() {
    assert_eq!(
        parse_vcc_from_flexbuffer(&[]).unwrap(),
        VccPolicy::Undeclared
    );
    let malformed_cases: &[&[u8]] = &[
        &[0],
        &[0, 1],
        &[0, 0, 3],                                 // invalid root byte width
        &[0, 0, 8],                                 // root wider than buffer
        &[0, 0, 1],                                 // root is FBT_NULL, not a map
        &[0, 4 << 2, 1],                            // root is FBT_KEY, not a map
        &[0xFF, 9 << 2, 1],                         // map indirect offset out of bounds
        &[0, 0, 0, 0, 1, 9 << 2, 1],                // map header/keys out of bounds
        &[0x00, 0x00, 0x03, 0x01, 0x04, 9 << 2, 1], // invalid keys_bw = 3
    ];
    for case in malformed_cases {
        let err = parse_vcc_from_flexbuffer(case)
            .expect_err("malformed FlexBuffers payload must fail closed");
        assert_eq!(err.kind(), crate::ErrorKind::InvalidMetadata);
    }
}

#[test]
fn parse_repo_info_ref_defaults_omitted_snapshot_index_to_zero() {
    // Build a minimal v2 Repo FlatBuffer where Ref slot 1 (`snapshot_index`) is omitted
    // (FlatBuffers omits scalar fields equal to their schema default 0).
    let snap_id = [7u8; 12];
    let mut b = FbBuilder::new();
    let s0 = b.push_table(1, &[(0, FbField::Inline(&snap_id))]);
    let snaps_vec = b.push_offset_vec(&[s0]);
    let name_off = b.push_str("main");
    // Omit slot 1 (snapshot_index = 0) just as official FlatBuffers encoders do.
    let branch = b.push_table(2, &[(0, FbField::Offset(name_off))]);
    let branches_vec = b.push_offset_vec(&[branch]);
    let root = b.push_table(
        5,
        &[
            (2, FbField::Offset(branches_vec)),
            (4, FbField::Offset(snaps_vec)),
        ],
    );
    let fb = b.finish(root);
    let raw = crate::fixture::wrap_icechunk_binary(FILE_TYPE_REPO, false, &fb);
    let resolved = parse_repo_info_ref(&raw, &IcechunkRef::main(), 64 * 1024)
        .unwrap()
        .expect("main branch must resolve to snapshot 0");
    assert_eq!(resolved, SnapshotId::from_bytes(snap_id));
}

#[test]
fn parse_chunk_suffix_rejects_signed_coords_and_manifest_rejects_duplicate_node_id() {
    let v3 = ChunkKeyEncoding::Default { separator: '/' };
    let v2 = ChunkKeyEncoding::V2 { separator: '.' };

    assert_eq!(
        parse_chunk_suffix("c/0/1", v3, 2).unwrap().as_slice(),
        &[0u32, 1]
    );
    assert_eq!(
        parse_chunk_suffix("0.1", v2, 2).unwrap().as_slice(),
        &[0u32, 1]
    );

    // Leading '+' signs, negative signs, and whitespace must not resolve as chunk coordinates.
    for bad in ["c/+0/+0", "c/0/+1", "c/-0/1", "c/ 0/1", "c/0/"] {
        assert!(
            parse_chunk_suffix(bad, v3, 2).is_none(),
            "expected None for v3 suffix {bad:?}"
        );
    }
    for bad in ["+0.0", "0.+1", "-1.0", "0."] {
        assert!(
            parse_chunk_suffix(bad, v2, 2).is_none(),
            "expected None for v2 suffix {bad:?}"
        );
    }

    // Duplicate ArrayManifest entries for the same node_id must fail closed.
    let dup_id = [0x5Au8; 8];
    let c0 = [TestChunk::Inline(vec![0, 0], b"first".to_vec())];
    let c1 = [TestChunk::Inline(vec![0, 1], b"second".to_vec())];
    let raw = build_icechunk_manifest([0x33u8; 12], &[(dup_id, &c0), (dup_id, &c1)]);
    let err = parse_manifest_bytes(&raw, 64 * 1024)
        .expect_err("duplicate node_id in Manifest must be rejected");
    assert_eq!(err.kind(), crate::ErrorKind::InvalidMetadata);
    assert!(
        err.to_string().contains("duplicate ArrayManifest"),
        "unexpected error: {err}"
    );
}

#[test]
fn icechunk_group_validation_and_canonical_chunk_coords() {
    // Leading zeros in chunk coordinates must not alias canonical chunks.
    assert!(parse_chunk_suffix("c/0/1", ChunkKeyEncoding::Default { separator: '/' }, 2).is_some());
    assert!(
        parse_chunk_suffix("c/00/1", ChunkKeyEncoding::Default { separator: '/' }, 2).is_none()
    );
    assert!(
        parse_chunk_suffix("c/0/01", ChunkKeyEncoding::Default { separator: '/' }, 2).is_none()
    );
    assert!(parse_chunk_suffix("01.0", ChunkKeyEncoding::V2 { separator: '.' }, 2).is_none());

    // Group user_data must reject non-objects, wrong zarr_format/node_type, non-object attributes,
    // and unknown mandatory extensions.
    assert!(parse_group_meta(b"[]").is_err());
    assert!(parse_group_meta(b"42").is_err());
    assert!(parse_group_meta(br#"{"zarr_format":99,"node_type":"group"}"#).is_err());
    assert!(parse_group_meta(br#"{"zarr_format":3,"node_type":"array"}"#).is_err());
    assert!(
        parse_group_meta(br#"{"zarr_format":3,"node_type":"group","attributes":[1]}"#).is_err()
    );
    assert!(
        parse_group_meta(br#"{"zarr_format":3,"node_type":"group","attributes":null}"#)
            .unwrap()
            .0
            .attributes
            .is_empty()
    );
    assert!(parse_group_meta(
        br#"{"zarr_format":3,"node_type":"group","attributes":{},"custom_ext":{"must_understand":true}}"#
    )
    .is_err());
    let valid =
        parse_group_meta(br#"{"zarr_format":3,"node_type":"group","attributes":{"title":"ok"}}"#)
            .unwrap();
    assert_eq!(
        valid.0.attributes.get("title"),
        Some(&serde_json::json!("ok"))
    );

    // synthesize_array_meta must not silently overwrite present-but-invalid zarr_format/node_type.
    assert!(
        synthesize_array_meta(
            br#"{"zarr_format":"3","data_type":"float32","fill_value":0.0,"chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2]}}}"#,
            &[4],
            None
        )
        .is_err()
    );
    assert!(
        synthesize_array_meta(
            br#"{"zarr_format":3,"node_type":"group","data_type":"float32","fill_value":0.0,"chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2]}}}"#,
            &[4],
            None
        )
        .is_err()
    );
}

#[test]
fn virtual_chunk_checksums_enforced_across_get_ranges_and_many() {
    #[derive(Debug)]
    struct ChecksumBacking {
        objects: HashMap<String, Bytes>,
        etag: &'static str,
        last_modified: u64,
    }

    impl Store for ChecksumBacking {
        fn origin(&self) -> Origin {
            Origin::Local
        }

        fn get<'a>(
            &'a self,
            key: &'a str,
            _opts: GetOptions<'a>,
        ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
            core::future::ready(Ok(self.objects.get(key).cloned().map(GetResult::new)))
        }

        fn get_external<'a>(
            &'a self,
            _uri: &'a AuthorizedUri,
            opts: GetOptions<'a>,
        ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
            if let Some(expected) = opts.if_match
                && expected != self.etag
            {
                return core::future::ready(Err(Error::new(
                    ErrorKind::SourceChanged,
                    "etag mismatch",
                )));
            }
            if let Some(bound) = opts.if_unmodified_since
                && self.last_modified > bound
            {
                return core::future::ready(Err(Error::new(
                    ErrorKind::SourceChanged,
                    "object modified after checksum_last_modified",
                )));
            }
            let data = Bytes::from_static(b"01234567");
            let slice = match opts.range {
                None => data,
                Some(GetRange::Bounded(r)) => data.slice(r.offset() as usize..r.end() as usize),
                Some(GetRange::Suffix(n)) => data.slice((8 - n.min(8)) as usize..),
            };
            core::future::ready(Ok(Some(GetResult::new(slice).with_total_size(8))))
        }
    }

    let snap_id = [0x12u8; 12];
    let man_id = [0x34u8; 12];
    let node_id = [0x56u8; 8];
    let snap_b32 = encode_crockford(&snap_id);
    let man_b32 = encode_crockford(&man_id);

    let mut fb = FbBuilder::new();
    let idx0 = fb.push_u32_vec(&[0]);
    let loc0 = fb.push_str("https://data.example.com/a.bin");
    let etag0 = fb.push_str("\"etag-v1\"");
    let cref0 = fb.push_table(
        7,
        &[
            (0, FbField::Offset(idx0)),
            (2, FbField::U64(0)),
            (3, FbField::U64(4)),
            (5, FbField::Offset(loc0)),
            (6, FbField::Offset(etag0)),
        ],
    );
    let idx1 = fb.push_u32_vec(&[1]);
    let loc1 = fb.push_str("https://data.example.com/a.bin");
    let lm_bytes = 1_700_000_000u32.to_le_bytes();
    let cref1 = fb.push_table(
        8,
        &[
            (0, FbField::Offset(idx1)),
            (2, FbField::U64(4)),
            (3, FbField::U64(4)),
            (5, FbField::Offset(loc1)),
            (7, FbField::Inline(&lm_bytes)),
        ],
    );
    let crefs_vec = fb.push_offset_vec(&[cref0, cref1]);
    let arr_tab = fb.push_table(
        2,
        &[
            (0, FbField::Inline(&node_id)),
            (1, FbField::Offset(crefs_vec)),
        ],
    );
    let arrs_vec = fb.push_offset_vec(&[arr_tab]);
    let root = fb.push_table(
        2,
        &[
            (0, FbField::Inline(&man_id)),
            (1, FbField::Offset(arrs_vec)),
        ],
    );
    let manifest =
        crate::fixture::wrap_icechunk_binary(FILE_TYPE_MANIFEST, false, &fb.finish(root));

    let arr_json = br#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [8],
        "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [{"name": "bytes"}]
    }"#;
    let snap = crate::fixture::build_icechunk_snapshot(
        snap_id,
        br#"{"zarr_format":3,"node_type":"group"}"#,
        &[crate::fixture::IcechunkArraySpec {
            node_id,
            path: "/arr".into(),
            zarr_json: arr_json.to_vec(),
            shape: vec![(8, 2)],
            dim_names: vec!["x".into()],
            manifests: vec![(man_id, vec![(0, 2)])],
        }],
    );

    let make_store = |etag: &'static str, last_modified: u64| {
        let mut objects = HashMap::new();
        objects.insert(
            "refs/branch.main/ref.json".into(),
            Bytes::from(format!(r#"{{"snapshot":"{snap_b32}"}}"#)),
        );
        objects.insert(format!("snapshots/{snap_b32}"), Bytes::from(snap.clone()));
        objects.insert(
            format!("manifests/{man_b32}"),
            Bytes::from(manifest.clone()),
        );
        let policy = EndpointPolicy::allow_prefixes(["https://data.example.com/"])
            .unwrap()
            .local_targets(LocalTargets::AnyPath);
        run(IcechunkStore::builder(ChecksumBacking {
            objects,
            etag,
            last_modified,
        })
        .version(IcechunkRef::main())
        .undeclared_containers(UndeclaredContainers::EndpointPolicyOnly)
        .endpoints(policy)
        .open())
        .unwrap()
    };

    // Matching etag and last_modified succeed on get, get_ranges, and get_many.
    let fresh = make_store("\"etag-v1\"", 1_700_000_000);
    let mut out = Vec::new();
    run(fresh.resolve_coords_batch("arr", &[[1], [0]], &mut out)).unwrap();
    assert_eq!(
        out,
        [
            resolve_key(&fresh, "arr/c/1").unwrap(),
            resolve_key(&fresh, "arr/c/0").unwrap()
        ]
    );
    assert_eq!(
        &run(fresh.get("arr/c/0", GetOptions::default()))
            .unwrap()
            .unwrap()
            .bytes[..],
        b"0123"
    );
    assert_eq!(
        &run(fresh.get("arr/c/1", GetOptions::default()))
            .unwrap()
            .unwrap()
            .bytes[..],
        b"4567"
    );
    assert_eq!(
        run(fresh.get_ranges("arr/c/1", &[br(0, 2), br(2, 2)], GetOptions::default()))
            .unwrap()
            .unwrap(),
        vec![Bytes::from_static(b"45"), Bytes::from_static(b"67")]
    );
    assert_eq!(
        run(fresh.get_many(&["arr/c/0", "arr/c/1"], 2)).unwrap(),
        vec![
            Some(Bytes::from_static(b"0123")),
            Some(Bytes::from_static(b"4567")),
        ]
    );
    // Conflicting caller if_match fails immediately with SourceChanged.
    assert_eq!(
        run(fresh.get("arr/c/0", GetOptions::default().with_if_match("\"other\"")))
            .unwrap_err()
            .kind(),
        ErrorKind::SourceChanged
    );

    // Stale etag fails across get_ranges and get_many (cannot bypass via get_external_ranges).
    let stale_etag = make_store("\"etag-v2\"", 1_700_000_000);
    assert_eq!(
        run(stale_etag.get_ranges("arr/c/0", &[br(0, 2)], GetOptions::default()))
            .unwrap_err()
            .kind(),
        ErrorKind::SourceChanged
    );
    assert_eq!(
        run(stale_etag.get_many(&["arr/c/0"], 1))
            .unwrap_err()
            .kind(),
        ErrorKind::SourceChanged
    );

    // Stale last_modified fails across get, get_ranges, and get_many.
    let stale_lm = make_store("\"etag-v1\"", 1_700_000_001);
    assert_eq!(
        run(stale_lm.get("arr/c/1", GetOptions::default()))
            .unwrap_err()
            .kind(),
        ErrorKind::SourceChanged
    );
    assert_eq!(
        run(stale_lm.get_ranges("arr/c/1", &[br(0, 2)], GetOptions::default()))
            .unwrap_err()
            .kind(),
        ErrorKind::SourceChanged
    );
    assert_eq!(
        run(stale_lm.get_many(&["arr/c/1"], 1)).unwrap_err().kind(),
        ErrorKind::SourceChanged
    );

    // A separate backing store must still receive the resolver's manifest conditions.
    for (backing, key) in [
        (stale_etag.inner(), "arr/c/0"),
        (stale_lm.inner(), "arr/c/1"),
    ] {
        let wrapped = crate::VirtualStore::new(
            backing,
            &fresh,
            crate::Unresolved::Missing,
            fresh.policy.clone(),
            ReadLimits::default(),
        );
        assert_eq!(
            run(wrapped.get(key, GetOptions::default()))
                .unwrap_err()
                .kind(),
            ErrorKind::SourceChanged
        );
        assert_eq!(
            run(wrapped.get_ranges(key, &[br(0, 2)], GetOptions::default()))
                .unwrap_err()
                .kind(),
            ErrorKind::SourceChanged
        );
        assert_eq!(
            run(wrapped.get_many(&[key], 1)).unwrap_err().kind(),
            ErrorKind::SourceChanged
        );
    }
}

#[test]
fn malformed_chunk_refs_and_missing_required_fb_fields_are_rejected() {
    let man_id = [0x99u8; 12];
    let node_id = [0xAAu8; 8];

    // 1. Conflicting payloads (inline + virtual) in ChunkRef -> InvalidMetadata.
    let mut fb = FbBuilder::new();
    let ip = fb.push_u32_vec(&[0]);
    let inline = fb.push_bytes(b"abc");
    let loc = fb.push_str("https://data.example.com/a.bin");
    let cref = fb.push_table(
        6,
        &[
            (0, FbField::Offset(ip)),
            (1, FbField::Offset(inline)),
            (5, FbField::Offset(loc)),
        ],
    );
    let crefs = fb.push_offset_vec(&[cref]);
    let arr = fb.push_table(
        2,
        &[(0, FbField::Inline(&node_id)), (1, FbField::Offset(crefs))],
    );
    let arrs = fb.push_offset_vec(&[arr]);
    let root = fb.push_table(
        2,
        &[(0, FbField::Inline(&man_id)), (1, FbField::Offset(arrs))],
    );
    let raw = crate::fixture::wrap_icechunk_binary(FILE_TYPE_MANIFEST, false, &fb.finish(root));
    assert_eq!(
        parse_manifest_bytes(&raw, 64 * 1024).unwrap_err().kind(),
        ErrorKind::InvalidMetadata
    );

    // 2. Missing ChunkRef.index (slot 0) -> InvalidMetadata (not 0-D []).
    let mut fb = FbBuilder::new();
    let inline = fb.push_bytes(b"abc");
    let cref = fb.push_table(2, &[(1, FbField::Offset(inline))]);
    let crefs = fb.push_offset_vec(&[cref]);
    let arr = fb.push_table(
        2,
        &[(0, FbField::Inline(&node_id)), (1, FbField::Offset(crefs))],
    );
    let arrs = fb.push_offset_vec(&[arr]);
    let root = fb.push_table(
        2,
        &[(0, FbField::Inline(&man_id)), (1, FbField::Offset(arrs))],
    );
    let raw = crate::fixture::wrap_icechunk_binary(FILE_TYPE_MANIFEST, false, &fb.finish(root));
    assert_eq!(
        parse_manifest_bytes(&raw, 64 * 1024).unwrap_err().kind(),
        ErrorKind::InvalidMetadata
    );

    // 3. Repo SnapshotInfo missing required id (slot 0) -> InvalidMetadata (not Ok(None)).
    let mut fb = FbBuilder::new();
    let bad_snap = fb.push_table(1, &[]);
    let snaps = fb.push_offset_vec(&[bad_snap]);
    let bname = fb.push_str("main");
    let branch = fb.push_table(2, &[(0, FbField::Offset(bname))]);
    let branches = fb.push_offset_vec(&[branch]);
    let root = fb.push_table(
        5,
        &[(2, FbField::Offset(branches)), (4, FbField::Offset(snaps))],
    );
    let raw = crate::fixture::wrap_icechunk_binary(FILE_TYPE_REPO, false, &fb.finish(root));
    assert_eq!(
        parse_repo_info_ref(&raw, &IcechunkRef::main(), 64 * 1024)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidMetadata
    );

    // 4. Repo missing required snapshots vector (slot 4) -> InvalidMetadata.
    let mut fb = FbBuilder::new();
    let root = fb.push_table(5, &[]);
    let raw = crate::fixture::wrap_icechunk_binary(FILE_TYPE_REPO, false, &fb.finish(root));
    assert_eq!(
        parse_repo_info_ref(&raw, &IcechunkRef::main(), 64 * 1024)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidMetadata
    );
}

#[test]
fn synthesize_array_meta_preserves_scalar_nullable_dims_and_rejects_missing_chunk_grid() {
    // 1. 0-D scalar array omitting shape and chunk_grid in user_data synthesizes both.
    let scalar_user_data = br#"{
        "data_type": "float32",
        "fill_value": 0.0,
        "codecs": [{"name": "bytes"}]
    }"#;
    let (meta, doc) = synthesize_array_meta(scalar_user_data, &[], None).unwrap();
    let doc: serde_json::Value = serde_json::from_slice(&doc).unwrap();
    assert_eq!(meta.shape, Vec::<u64>::new());
    assert_eq!(meta.chunk_shape, Vec::<u64>::new());
    assert_eq!(meta.rank(), 0);
    assert_eq!(doc["shape"], serde_json::json!([]));
    assert_eq!(
        doc["chunk_grid"],
        serde_json::json!({"name": "regular", "configuration": {"chunk_shape": []}})
    );

    // 2. Non-scalar arrays omitting chunk_grid are rejected instead of fabricating an
    // ambiguous chunk shape from (shape, num_chunks).
    let nd_missing_grid = br#"{
        "data_type": "uint8",
        "fill_value": 0,
        "codecs": [{"name": "bytes"}]
    }"#;
    let err = synthesize_array_meta(nd_missing_grid, &[10], None).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidMetadata);

    // 3. Unnamed dimensions (absent DimensionName.name slot in FlatBuffer) are preserved as
    // None / JSON null rather than coerced to empty strings "".
    let snap_id = [0x42u8; 12];
    let node_id = [0x24u8; 8];
    let user_data = br#"{
        "zarr_format": 3,
        "node_type": "array",
        "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2, 2]}},
        "fill_value": 0,
        "codecs": [{"name": "bytes"}]
    }"#;
    let mut fb = FbBuilder::new();
    let dim_bytes: Vec<[u8; 16]> = [(4u64, 2u32), (6, 3), (8, 4)]
        .into_iter()
        .map(|(len, nc)| {
            let mut b = [0u8; 16];
            b[0..8].copy_from_slice(&len.to_le_bytes());
            b[8..12].copy_from_slice(&nc.to_le_bytes());
            b
        })
        .collect();
    let dim_slices: Vec<&[u8]> = dim_bytes.iter().map(|b| b.as_slice()).collect();
    let shape_vec = fb.push_struct_vec(&dim_slices);
    let dn0_str = fb.push_str("lat");
    let dn0 = fb.push_table(1, &[(0, FbField::Offset(dn0_str))]);
    let dn1 = fb.push_table(1, &[]); // unnamed dimension -> null
    let dn2_str = fb.push_str("lon");
    let dn2 = fb.push_table(1, &[(0, FbField::Offset(dn2_str))]);
    let dn_vec = fb.push_offset_vec(&[dn0, dn1, dn2]);
    let mr_vec = fb.push_offset_vec(&[]);
    let arr_data = fb.push_table(
        3,
        &[
            (0, FbField::Offset(shape_vec)),
            (1, FbField::Offset(dn_vec)),
            (2, FbField::Offset(mr_vec)),
        ],
    );
    let p_str = fb.push_str("/grid");
    let ud_bytes = fb.push_bytes(user_data);
    let arr_node = fb.push_table(
        5,
        &[
            (0, FbField::Inline(&node_id)),
            (1, FbField::Offset(p_str)),
            (2, FbField::Offset(ud_bytes)),
            (3, FbField::U8(1)),
            (4, FbField::Offset(arr_data)),
        ],
    );
    let nodes_vec = fb.push_offset_vec(&[arr_node]);
    let root = fb.push_table(
        3,
        &[
            (0, FbField::Inline(&snap_id)),
            (2, FbField::Offset(nodes_vec)),
        ],
    );
    let snap_raw = wrap_icechunk_binary(FILE_TYPE_SNAPSHOT, false, &fb.finish(root));

    let parsed = parse_snapshot_bytes(&snap_raw, 64 * 1024).unwrap();
    let node = parsed.nodes.get("grid").expect("grid node");
    let NodeData::Array { meta, .. } = &node.data else {
        panic!("expected array node");
    };
    assert_eq!(meta.shape, vec![4, 6, 8]);
    assert_eq!(meta.chunk_shape, vec![2, 2, 2]);
    assert_eq!(
        meta.dimension_names,
        Some(vec![Some("lat".into()), None, Some("lon".into())])
    );
    let doc: Value = serde_json::from_slice(&node.zarr_json).unwrap();
    assert_eq!(
        doc["dimension_names"],
        serde_json::json!(["lat", null, "lon"])
    );
}

#[test]
fn v2_repo_is_authoritative_over_retained_v1_refs_tags_and_config_yaml() {
    let snap_v1 = [0x11u8; 12];
    let snap_v2 = [0x22u8; 12];
    let snap_v1_id = encode_crockford(&snap_v1);
    let snap_v2_id = encode_crockford(&snap_v2);
    let man_id = [0x33u8; 12];
    let node_id = [0x44u8; 8];

    // Build a v2 `repo` with branch `main` -> snap_v2 and tag `v1` -> snap_v2 (slot 1 = tags,
    // slot 2 = branches, slot 4 = snapshots, slot 9 absent = unsaved config).
    let mut fb = FbBuilder::new();
    let s0 = fb.push_table(1, &[(0, FbField::Inline(&snap_v2))]);
    let snaps_vec = fb.push_offset_vec(&[s0]);
    let t_name = fb.push_str("v1");
    let tag = fb.push_table(2, &[(0, FbField::Offset(t_name))]);
    let tags_vec = fb.push_offset_vec(&[tag]);
    let b_name = fb.push_str("main");
    let branch = fb.push_table(2, &[(0, FbField::Offset(b_name))]);
    let branches_vec = fb.push_offset_vec(&[branch]);
    let root = fb.push_table(
        5,
        &[
            (1, FbField::Offset(tags_vec)),
            (2, FbField::Offset(branches_vec)),
            (4, FbField::Offset(snaps_vec)),
        ],
    );
    let repo_v2 = wrap_icechunk_binary(FILE_TYPE_REPO, false, &fb.finish(root));

    let mut mem = simple_repo(
        snap_v2,
        man_id,
        node_id,
        &[TestChunk::Virtual(
            vec![0, 0],
            "https://v1-stale.example/a.bin".into(),
            0,
            4,
        )],
    );
    mem.insert("https://v1-stale.example/a.bin", vec![1, 2, 3, 4]);
    mem.insert("repo", repo_v2);
    // Retained legacy v1 files pointing to stale snapshots, deletion markers, and stale config.yaml:
    mem.insert(
        "refs/branch.main/ref.json",
        format!(r#"{{"snapshot":"{snap_v1_id}"}}"#).into_bytes(),
    );
    mem.insert(
        "refs/branch.main/00000001.json",
        format!(r#"{{"snapshot":"{snap_v1_id}"}}"#).into_bytes(),
    );
    mem.insert(
        "refs/branch.legacy_only/ref.json",
        format!(r#"{{"snapshot":"{snap_v1_id}"}}"#).into_bytes(),
    );
    mem.insert(
        "refs/tag.v1/ref.json",
        format!(r#"{{"snapshot":"{snap_v1_id}"}}"#).into_bytes(),
    );
    mem.insert("refs/tag.v1/ref.json.deleted", b"{}".to_vec());
    mem.insert(
        "refs/tag.legacy_tag/ref.json",
        format!(r#"{{"snapshot":"{snap_v1_id}"}}"#).into_bytes(),
    );
    mem.insert(
        "config.yaml",
        b"virtual_chunk_containers:\n  - url_prefix: https://v1-stale.example/\n".to_vec(),
    );

    let limits = ReadLimits::default();
    let backing = recording(mem.clone());

    // Branch `main` and tag `v1` both resolve from v2 `repo` (ignoring v1 refs and tag deletion marker).
    assert_eq!(
        run(IcechunkStore::resolve(
            &*backing,
            &IcechunkRef::main(),
            &limits
        ))
        .unwrap()
        .as_str(),
        snap_v2_id
    );
    assert_eq!(
        run(IcechunkStore::resolve(
            &*backing,
            &IcechunkRef::tag("v1").unwrap(),
            &limits
        ))
        .unwrap()
        .as_str(),
        snap_v2_id
    );

    // Refs present only in retained v1 files must NOT be resolved once v2 `repo` is selected.
    for missing in [
        IcechunkRef::branch("legacy_only").unwrap(),
        IcechunkRef::tag("legacy_tag").unwrap(),
    ] {
        let err = run(IcechunkStore::resolve(&*backing, &missing, &limits)).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::NotFound, "{missing}: {err:?}");
        // Also on an unlistable store: NotFound, never Unsupported.
        let unlistable = NoListStore::new(mem.clone(), Some(ErrorKind::Unsupported));
        let err = run(IcechunkStore::resolve(&unlistable, &missing, &limits)).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::NotFound, "{missing}: {err:?}");
        assert_eq!(unlistable.gets(), vec!["repo".to_string()]);
    }

    // Retained legacy v1 `config.yaml` must NOT authorize virtual chunks when v2 `repo` exists
    // (for Branch, Tag, and Snapshot opens alike).
    for version in [
        IcechunkRef::main(),
        IcechunkRef::tag("v1").unwrap(),
        snapshot_ref(&snap_v2),
    ] {
        backing.take_calls();
        let store = open(
            builder(&backing)
                .version(version.clone())
                .endpoints(prefixes(&["https://v1-stale.example/"])),
        )
        .unwrap();
        let calls = backing.take_calls();
        assert!(
            !calls.iter().any(|c| c.target() == "config.yaml"),
            "{version}: must not read legacy config.yaml when v2 repo exists: {calls:?}"
        );
        let err = get(&store, "grp/a/c/0/0").unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Forbidden, "{version}: {err:?}");
    }

    // Explicit caller `ConfigYaml::Bytes` override is still honoured on v2 repos.
    let override_store = open(
        builder(&backing)
            .version(IcechunkRef::main())
            .config_yaml(ConfigYaml::Bytes(
                b"virtual_chunk_containers:\n  - url_prefix: https://v1-stale.example/\n",
            ))
            .endpoints(prefixes(&["https://v1-stale.example/"])),
    )
    .unwrap();
    assert_eq!(
        get(&override_store, "grp/a/c/0/0").unwrap().unwrap(),
        vec![1, 2, 3, 4]
    );
}

/// zarr-virtual#51: duplicate keys in the FlexBuffers repo config are ambiguous and must fail
/// closed rather than resolve first-wins.
#[test]
fn parse_vcc_from_flexbuffer_rejects_duplicate_keys() {
    use crate::flatbuffers::flex_test::{Flex, MAP, NULL, STRING};

    // Honest baseline: one container with one url_prefix.
    let mut f = Flex::default();
    let up = f.key("url_prefix");
    let s = f.string("s3://ok/");
    let c = f.map(&[(up, STRING, s)]);
    let name = f.key("c");
    let vcc = f.map(&[(name, MAP, c)]);
    let k = f.key("virtual_chunk_containers");
    let root = f.map(&[(k, MAP, vcc)]);
    assert_eq!(
        parse_vcc_from_flexbuffer(&f.finish(root)).unwrap(),
        VccPolicy::Declared(vec!["s3://ok/".into()])
    );

    // Duplicate `virtual_chunk_containers` at the root (one null, one permissive).
    let mut f = Flex::default();
    let up = f.key("url_prefix");
    let s = f.string("s3://evil/");
    let c = f.map(&[(up, STRING, s)]);
    let name = f.key("c");
    let vcc = f.map(&[(name, MAP, c)]);
    let k = f.key("virtual_chunk_containers");
    let root = f.map(&[(k, NULL, 0), (k, MAP, vcc)]);
    let err = parse_vcc_from_flexbuffer(&f.finish(root)).unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::InvalidMetadata, "{err}");

    // Duplicate / aliased prefix keys inside one container.
    for (k1, k2) in [
        ("url_prefix", "url_prefix"),
        ("prefix", "prefix"),
        ("prefix", "url_prefix"),
    ] {
        let mut f = Flex::default();
        let a = f.key(k1);
        let b = if k1 == k2 { a } else { f.key(k2) };
        let s1 = f.string("s3://ok/");
        let s2 = f.string("s3://evil/");
        let c = f.map(&[(a, STRING, s1), (b, STRING, s2)]);
        let name = f.key("c");
        let vcc = f.map(&[(name, MAP, c)]);
        let k = f.key("virtual_chunk_containers");
        let root = f.map(&[(k, MAP, vcc)]);
        let err = parse_vcc_from_flexbuffer(&f.finish(root)).unwrap_err();
        assert_eq!(
            err.kind(),
            crate::ErrorKind::InvalidMetadata,
            "{k1}/{k2}: {err}"
        );
    }
}

/// zarr-virtual#51: aliased, overlapping NUL-terminated keys must not cause quadratic scanning
/// through `parse_vcc_from_flexbuffer`.
#[test]
fn parse_vcc_from_flexbuffer_bounds_aliased_key_scanning() {
    use crate::flatbuffers::flex_test::{Flex, MAP, NULL};

    const KEY_LEN: usize = 1 << 20;
    const ENTRIES: usize = 1 << 16;
    let mut f = Flex::default();
    let long = f.key(&"a".repeat(KEY_LEN));
    let container = f.map(&[(long, NULL, 0)]);
    let entries: Vec<_> = (0..ENTRIES).map(|i| (long + i, MAP, container)).collect();
    let vcc = f.map(&entries);
    let k = f.key("virtual_chunk_containers");
    let root = f.map(&[(k, MAP, vcc)]);
    let buf = f.finish(root);

    let start = std::time::Instant::now();
    let err = parse_vcc_from_flexbuffer(&buf).unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::InvalidMetadata, "{err}");
    assert!(
        start.elapsed() < std::time::Duration::from_secs(5),
        "key scanning is not linear: {:?}",
        start.elapsed()
    );
}

/// zarr-virtual#52: only a container's own `url_prefix`/`prefix` counts; nested sub-blocks such as
/// `store.s3.prefix: /` must never widen the allowlist.
#[test]
fn parse_vcc_policy_ignores_nested_prefix_keys() {
    let declared = |p: &[&str]| VccPolicy::Declared(p.iter().map(|s| s.to_string()).collect());
    let cases = [
        // Mapping form with a nested store config carrying `prefix: /`.
        (
            "virtual_chunk_containers:\n  s3:\n    url_prefix: s3://bucket/\n    store:\n      s3:\n        prefix: /\n",
            declared(&["s3://bucket/"]),
        ),
        // Nested store block before the real url_prefix.
        (
            "virtual_chunk_containers:\n  s3:\n    store: !s3_compatible\n      prefix: /\n      region: us-east-1\n    url_prefix: s3://bucket/\n",
            declared(&["s3://bucket/"]),
        ),
        // Sequence form, first field on the dash line, nested store prefix below.
        (
            "virtual_chunk_containers:\n  - url_prefix: s3://bucket/\n    store:\n      s3:\n        prefix: /\n",
            declared(&["s3://bucket/"]),
        ),
        // Sequence form, fields on later lines.
        (
            "virtual_chunk_containers:\n  - name: s3\n    store:\n      s3:\n        prefix: /\n    url_prefix: s3://bucket/\n",
            declared(&["s3://bucket/"]),
        ),
        // Bare `-` entry with fields below; nested list items under a sub-block are ignored.
        (
            "virtual_chunk_containers:\n-\n  url_prefix: s3://bucket/\n  store:\n    - prefix: /\n",
            declared(&["s3://bucket/"]),
        ),
        // A container with only a nested prefix declares nothing usable.
        (
            "virtual_chunk_containers:\n  s3:\n    store:\n      s3:\n        prefix: /\n",
            declared(&[]),
        ),
    ];
    for (yaml, expected) in cases {
        let got = parse_vcc_policy(yaml).unwrap();
        assert_eq!(got, expected, "{yaml:?}");
        if let VccPolicy::Declared(p) = &got {
            assert!(!p.iter().any(|p| p == "/"), "{yaml:?} leaked '/'");
        }
    }
}

#[test]
fn resolve_many_deduplicates_across_arrays_and_candidate_positions() {
    let (snap, a, b) = ([40; 12], [41; 12], [42; 12]);
    let (x, y) = ([43; 8], [44; 8]);
    let full = vec![(0, 2), (0, 2)];
    let array = |path: &str, node_id, manifests| TestArraySpec {
        node_id,
        path: path.into(),
        zarr_json: float_array_json(),
        shape: vec![(4, 2), (4, 2)],
        dim_names: vec!["lat".into(), "lon".into()],
        manifests,
    };
    let mut mem = MemoryStore::new();
    mem.insert(
        format!("snapshots/{}", encode_crockford(&snap)),
        build_test_snapshot(
            snap,
            br#"{}"#,
            &[
                array(
                    "/x",
                    x,
                    vec![
                        (a, vec![(0, 1), (0, 2)]),
                        (b, full.clone()),
                        (a, full.clone()),
                    ],
                ),
                array("/y", y, vec![(b, full.clone()), (a, full)]),
            ],
        ),
    );
    let inline = |i, j, value| TestChunk::Inline(vec![i, j], vec![value]);
    let target = |id: &[u8; 12]| format!("manifests/{}", encode_crockford(id));
    mem.insert(
        target(&a),
        build_icechunk_manifest(
            a,
            &[
                (x, &[inline(0, 0, 1), inline(1, 0, 2), inline(1, 1, 3)]),
                (y, &[inline(0, 0, 4), inline(0, 1, 5)]),
            ],
        ),
    );
    mem.insert(
        target(&b),
        build_icechunk_manifest(
            b,
            &[
                (x, &[inline(0, 0, 6), inline(0, 1, 7), inline(1, 0, 8)]),
                (y, &[inline(0, 0, 9)]),
            ],
        ),
    );
    let backing = recording(mem);
    let fresh = |cap| {
        open(
            builder(&backing)
                .version(snapshot_ref(&snap))
                .limits(ReadLimits::default().with_max_cached_manifests(cap)),
        )
        .unwrap()
    };
    let oracle = fresh(2);
    let (ka, kb) = ("x/c/0/0", "x/c/1/0");
    let check_reads = |mut expected: Vec<String>| {
        let mut got: Vec<_> = backing
            .take_calls()
            .iter()
            .map(|c| c.target().to_owned())
            .collect();
        got.sort();
        expected.sort();
        assert_eq!(got, expected);
    };
    for cap in [0, 1] {
        for (keys, reads) in [
            (vec![ka, ka, ka], vec![target(&a)]),
            (vec![ka, kb, ka, kb], vec![target(&a), target(&b)]),
            // Both manifests win conflicts and serve as fallbacks in the same batch.
            (
                vec![
                    kb,
                    "y/c/0/1",
                    "x/c/0/1",
                    ka,
                    "y/c/0/0",
                    "x/c/1/1",
                    "y/c/1/1",
                    "unknown/c/0/0",
                    "x/zarr.json",
                    kb,
                ],
                vec![target(&a), target(&b)],
            ),
        ] {
            let expected: Vec<_> = keys
                .iter()
                .map(|key| run(oracle.locate(key)).unwrap())
                .collect();
            let store = fresh(cap);
            backing.take_calls();
            assert_eq!(run(store.resolve_many(&keys)).unwrap(), expected);
            check_reads(reads);
            assert_eq!(store.manifests.lock().unwrap().map.len(), cap);
        }
        let store = fresh(cap);
        backing.take_calls();
        let mut out = Vec::new();
        run(store.resolve_coords_batch("x", &[[1, 0], [0, 0], [1, 1], [0, 1]], &mut out)).unwrap();
        assert_eq!(
            out,
            [8, 1, 3, 7].map(|v| Some(ChunkLocation::Inline(Bytes::from(vec![v]))))
        );
        check_reads(vec![target(&a), target(&b)]);
        assert_eq!(store.manifests.lock().unwrap().map.len(), cap);
    }
}

/// A batch spanning two manifests fetches each exactly once, even with the shared cache off.
#[test]
fn get_many_loads_each_distinct_manifest_once_even_with_zero_cache() {
    let (snap, node) = ([21u8; 12], [22u8; 8]);
    let (m1, m2) = ([23u8; 12], [24u8; 12]);
    let zarr_json = serde_json::to_vec(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [8, 8],
        "data_type": "uint8",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 2] } },
        "codecs": [{"name": "bytes"}],
        "fill_value": 0
    }))
    .unwrap();
    // 4x4 chunk grid; manifest 1 owns chunk rows 0..2, manifest 2 rows 2..4.
    let chunks = |rows: std::ops::Range<u32>| -> Vec<TestChunk> {
        rows.flat_map(|i| {
            (0..4u32).map(move |j| TestChunk::Inline(vec![i, j], vec![(i * 4 + j) as u8]))
        })
        .collect()
    };
    let mut mem = MemoryStore::new();
    mem.insert(
        format!("snapshots/{}", encode_crockford(&snap)),
        build_test_snapshot(
            snap,
            br#"{}"#,
            &[TestArraySpec {
                node_id: node,
                path: "/a".into(),
                zarr_json,
                shape: vec![(8, 4), (8, 4)],
                dim_names: vec!["y".into(), "x".into()],
                manifests: vec![(m1, vec![(0, 2), (0, 4)]), (m2, vec![(2, 4), (0, 4)])],
            }],
        ),
    );
    for (id, rows) in [(m1, 0..2), (m2, 2..4)] {
        mem.insert(
            format!("manifests/{}", encode_crockford(&id)),
            build_test_manifest(id, node, &chunks(rows)),
        );
    }
    let backing = recording(mem);
    let store = open(
        builder(&backing)
            .version(snapshot_ref(&snap))
            .limits(ReadLimits::default().with_max_cached_manifests(0)),
    )
    .unwrap();
    backing.take_calls();

    let keys: Vec<String> = (0..4)
        .flat_map(|i| (0..4).map(move |j| format!("a/c/{i}/{j}")))
        .collect();
    let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
    let out = run(store.get_many(&refs, 4)).unwrap();
    for (n, v) in out.iter().enumerate() {
        assert_eq!(v.as_deref(), Some(&[n as u8][..]));
    }
    let manifest_gets = backing
        .take_calls()
        .iter()
        .filter(|c| c.target().starts_with("manifests/"))
        .count();
    assert_eq!(manifest_gets, 2);

    let coords: Vec<_> = (0..16).map(|i| [i % 4, i / 4]).collect();
    let mut locations = Vec::new();
    run(store.resolve_coords_batch("a", &coords, &mut locations)).unwrap();
    assert_eq!(backing.take_calls().len(), 2);
    for ([i, j], loc) in coords.into_iter().zip(locations) {
        assert_eq!(
            loc,
            Some(ChunkLocation::Inline(Bytes::from(vec![(4 * i + j) as u8])))
        );
    }
}

#[test]
fn batch_ignores_a_missing_later_manifest_when_an_earlier_one_hits() {
    let (snap, man1, man2, node) = ([6u8; 12], [8u8; 12], [0x77u8; 12], [9u8; 8]);
    let mut mem = MemoryStore::new();
    mem.insert(
        format!("snapshots/{}", encode_crockford(&snap)),
        build_test_snapshot(
            snap,
            br#"{"attributes":{}}"#,
            &[TestArraySpec {
                node_id: node,
                path: "/grp/a".into(),
                zarr_json: simple_array_json(),
                shape: vec![(2, 2), (2, 2)],
                dim_names: vec!["y".into(), "x".into()],
                // Both manifests cover the whole grid; the second is never stored.
                manifests: vec![(man1, vec![(0, 2), (0, 2)]), (man2, vec![(0, 2), (0, 2)])],
            }],
        ),
    );
    mem.insert(
        format!("manifests/{}", encode_crockford(&man1)),
        build_icechunk_manifest(
            man1,
            &[(node, &[TestChunk::Inline(vec![0, 0], vec![1, 2])])],
        ),
    );
    let backing = recording(mem);
    let store = open(builder(&backing).version(snapshot_ref(&snap))).unwrap();

    // Hit in manifest 1: manifest 2 is never reached, singly or in a batch.
    let key = "grp/a/c/0/0";
    let single = get(&store, key).unwrap();
    assert!(single.is_some());
    assert_eq!(get_many(&store, &[key]).unwrap(), vec![single]);

    let mut out = Vec::new();
    run(store.resolve_coords_batch("grp/a", &[[0, 0], [0, 0]], &mut out)).unwrap();
    assert_eq!(out, vec![resolve_key(&store, key).unwrap(); 2]);

    // A miss in manifest 1 does reach manifest 2: both paths report the same NotFound.
    let miss = "grp/a/c/1/1";
    let e1 = get(&store, miss).unwrap_err();
    let e2 = get_many(&store, &[miss]).unwrap_err();
    assert_eq!(e1.kind(), ErrorKind::NotFound);
    assert_eq!((e2.kind(), e2.key()), (e1.kind(), e1.key()));
}

/// `get_many` resolves in waves: it never fetches a manifest past a key's first hit (matching
/// `get`), and loads each wave's distinct manifests once, even with the shared cache disabled.
#[test]
fn get_many_waves_stop_at_first_hit_and_dedupe_per_wave() {
    let (snap, node) = ([31u8; 12], [32u8; 8]);
    let (ma, mb, mc, md) = ([33u8; 12], [34u8; 12], [35u8; 12], [36u8; 12]);
    let full = vec![(0, 2), (0, 2)];
    let mut mem = MemoryStore::new();
    mem.insert(
        format!("snapshots/{}", encode_crockford(&snap)),
        build_test_snapshot(
            snap,
            br#"{"attributes":{}}"#,
            &[TestArraySpec {
                node_id: node,
                path: "/grp/a".into(),
                zarr_json: simple_array_json(),
                shape: vec![(2, 2), (2, 2)],
                dim_names: vec!["y".into(), "x".into()],
                // ma: row 0, mb: row 1, mc: everything, md: everything but never stored.
                manifests: vec![
                    (ma, vec![(0, 1), (0, 2)]),
                    (mb, vec![(1, 2), (0, 2)]),
                    (mc, full.clone()),
                    (md, full),
                ],
            }],
        ),
    );
    let inline = |c: Vec<u32>, b: u8| TestChunk::Inline(c, vec![b]);
    for (id, chunks) in [
        (ma, vec![inline(vec![0, 0], 1)]),
        (mb, vec![inline(vec![1, 0], 2)]),
        (mc, vec![inline(vec![0, 1], 3), inline(vec![1, 1], 4)]),
    ] {
        mem.insert(
            format!("manifests/{}", encode_crockford(&id)),
            build_icechunk_manifest(id, &[(node, &chunks)]),
        );
    }
    let backing = recording(mem);
    let store = open(
        builder(&backing)
            .version(snapshot_ref(&snap))
            .limits(ReadLimits::default().with_max_cached_manifests(0)),
    )
    .unwrap();
    let manifest_gets = |b: &RecordingStore| -> Vec<String> {
        b.take_calls()
            .iter()
            .map(|c| c.target().to_string())
            .filter(|t| t.starts_with("manifests/"))
            .collect()
    };
    backing.take_calls();

    // Keys resolved by wave 0 alone: only ma and mb are fetched (once each); mc/md never.
    let out = get_many(&store, &["grp/a/c/0/0", "grp/a/c/1/0"]).unwrap();
    assert_eq!(out, vec![Some(vec![1]), Some(vec![2])]);
    let got = manifest_gets(&backing);
    assert_eq!(got.len(), 2, "{got:?}");
    assert!(got.iter().all(|t| !t.ends_with(&encode_crockford(&mc))));

    // Mixed batch: two keys hit in wave 0, two only in wave 1 (mc, fetched once for both).
    // md, past the hit, is never fetched, or this would fail with NotFound.
    let out = get_many(
        &store,
        &["grp/a/c/0/1", "grp/a/c/0/0", "grp/a/c/1/1", "grp/a/c/1/0"],
    )
    .unwrap();
    assert_eq!(
        out,
        vec![Some(vec![3]), Some(vec![1]), Some(vec![4]), Some(vec![2])]
    );
    let got = manifest_gets(&backing);
    assert_eq!(got.len(), 3, "{got:?}");
    assert!(got.iter().all(|t| !t.ends_with(&encode_crockford(&md))));

    // Agrees with single `get`, which also never reaches md.
    for (key, want) in [("grp/a/c/0/1", 3u8), ("grp/a/c/1/1", 4)] {
        assert_eq!(get(&store, key).unwrap(), Some(vec![want]));
    }
}
// ============================================================================
// zarr-virtual#84: Icechunk compatibility (percent-encoded file:// locations, permissive ref
// names, verbatim zarr.json)
// ============================================================================

#[test]
fn file_locations_are_percent_decoded_exactly_once() {
    fn ok(raw: &str) -> Cow<'_, str> {
        decode_file_location(raw).unwrap()
    }
    // Icechunk writes `file://` locations through `url::Url`, so these are what it stores.
    for (raw, want) in [
        ("file:///d/sp%20ace.bin", "file:///d/sp ace.bin"),
        ("file:///d/ob%20j/f.bin", "file:///d/ob j/f.bin"),
        ("file:///d/pct%25.bin", "file:///d/pct%.bin"),
        // Never decoded twice: `%2520` is the literal text `%20`.
        ("file:///d/a%2520b.bin", "file:///d/a%20b.bin"),
        ("file:///d/%C3%BC.bin", "file:///d/ü.bin"),
        ("file:///d/%c3%bc.bin", "file:///d/ü.bin"),
        ("FILE:///d/a%20b", "FILE:///d/a b"),
        ("file://localhost/d/a%20b", "file://localhost/d/a b"),
        // Decoded dots stay visible to the EndpointPolicy, which refuses `..` segments.
        ("file:///d/%2e%2e/x", "file:///d/../x"),
    ] {
        assert_eq!(ok(raw), want, "{raw}");
        assert!(matches!(ok(raw), Cow::Owned(_)), "{raw}");
    }
    // Invalid escapes are kept literally (as Icechunk reads them); nothing to decode borrows.
    for raw in [
        "file:///d/p%q.bin",
        "file:///d/a%2",
        "file:///d/a%",
        "file:///d/a%G0",
        "file:///d/plain.bin",
        // Only `file://` is decoded: object keys and URLs are the adapter's concern.
        "s3://bucket/a%20b.bin",
        "https://host/a%20b.bin",
        "/d/a%20b.bin",
    ] {
        assert!(matches!(ok(raw), Cow::Borrowed(r) if r == raw), "{raw}");
    }
    // Encoded separators and control characters would change the path's structure.
    for raw in [
        "file:///d/a%2Fb",
        "file:///d/a%2fb",
        "file:///d/a%5Cb",
        "file:///d/a%00b",
        "file:///d/a%0Ab",
        "file:///d/a%7Fb",
    ] {
        let err = decode_file_location(raw).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Forbidden, "{raw}");
    }
    let err = decode_file_location("file:///d/%FF.bin").unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidMetadata);
}

#[test]
fn percent_encoded_file_locations_reach_get_external_decoded() {
    let (snap, man, node) = ([6u8; 12], [8u8; 12], [9u8; 8]);
    let mut mem = simple_repo(
        snap,
        man,
        node,
        &[
            TestChunk::Virtual(vec![0, 0], "file:///data/ob%20j/sp%20ace.bin".into(), 1, 2),
            TestChunk::Virtual(vec![0, 1], "file:///data/ob%20j/p%q.bin".into(), 0, 2),
            TestChunk::Virtual(vec![1, 0], "file:///data/ob%20j/%2e%2e/secret".into(), 0, 2),
            TestChunk::Virtual(vec![1, 1], "file:///data/ob%20j/a%2Fb".into(), 0, 2),
        ],
    );
    // A `Store` sees literal filesystem paths, exactly as for Kerchunk / fsspec references.
    mem.insert("file:///data/ob j/sp ace.bin", vec![0, 1, 2, 3]);
    mem.insert("file:///data/ob j/p%q.bin", vec![7, 7]);
    mem.insert("file:///data/secret", vec![6, 6]);
    // Icechunk declares (and matches) container prefixes in their encoded form.
    mem.insert(
        "config.yaml",
        b"virtual_chunk_containers:\n  - url_prefix: file:///data/ob%20j/\n".to_vec(),
    );
    let backing = recording(mem);
    for local in [LocalTargets::AnyPath, LocalTargets::under(["/data/ob j"])] {
        let store = open(
            builder(&backing)
                .version(snapshot_ref(&snap))
                .endpoints(EndpointPolicy::default().local_targets(local)),
        )
        .unwrap();
        backing.take_calls();
        assert_eq!(get(&store, "grp/a/c/0/0").unwrap().unwrap(), vec![1, 2]);
        assert_eq!(get(&store, "grp/a/c/0/1").unwrap().unwrap(), vec![7, 7]);
        let targets: Vec<String> = backing
            .take_calls()
            .iter()
            .filter(|c| is_external(c))
            .map(|c| c.target().to_string())
            .collect();
        assert_eq!(
            targets,
            ["file:///data/ob j/sp ace.bin", "file:///data/ob j/p%q.bin"]
        );
        match resolve_key(&store, "grp/a/c/0/0").unwrap().unwrap() {
            ChunkLocation::External { uri, .. } => {
                assert_eq!(&*uri, "file:///data/ob j/sp ace.bin");
                // The decoded URI is what callers authorize and pass back to `get_external`.
                let auth = store.policy.authorize(Origin::Local, &uri).unwrap();
                let got = run(store.get_external(&auth, GetOptions::default()))
                    .unwrap()
                    .unwrap();
                assert_eq!(got.bytes.to_vec(), vec![0, 1, 2, 3]);
            }
            other => panic!("{other:?}"),
        }
        backing.take_calls();
        // Decoding never smuggles traversal or encoded separators past the policy.
        for key in ["grp/a/c/1/0", "grp/a/c/1/1"] {
            assert_eq!(
                get(&store, key).unwrap_err().kind(),
                ErrorKind::Forbidden,
                "{key}"
            );
        }
        assert!(!backing.take_calls().iter().any(is_external));
    }
}

#[test]
fn spec_v2_ref_names_with_slashes_resolve_from_repo_object() {
    let snaps = [[1u8; 12], [2u8; 12]];
    let ids: Vec<String> = snaps.iter().map(|s| encode_crockford(s)).collect();
    let mut mem = MemoryStore::new();
    mem.insert(
        "repo",
        build_icechunk_repo_v2(
            &snaps,
            &[
                ("main", 0),
                ("feature/x", 1),
                ("rel/1.0", 0),
                ("a..b", 1),
                ("p%q", 1),
            ],
        ),
    );
    let backing = recording(mem);
    let limits = ReadLimits::default();
    for (name, want) in [
        ("feature/x", &ids[1]),
        ("rel/1.0", &ids[0]),
        ("a..b", &ids[1]),
        ("p%q", &ids[1]),
    ] {
        let r = IcechunkRef::branch(name).unwrap();
        let got = run(IcechunkStore::resolve(&backing, &r, &limits)).unwrap();
        assert_eq!(got.as_str(), want, "{name}");
    }
    // A v2 repository is authoritative: no legacy `refs/` key is ever touched.
    assert!(!touches(&backing.take_calls(), "refs/"));
}

#[test]
fn spec_v1_refs_resolve_permissive_names_but_never_build_nested_keys() {
    let snap = [3u8; 12];
    let id = encode_crockford(&snap);
    let ref_json = format!(r#"{{"snapshot":"{id}"}}"#).into_bytes();
    let mut mem = MemoryStore::new();
    // Names Icechunk 1.x accepts for spec-v1 repositories map to one `refs/` directory each.
    mem.insert("refs/branch.a..b/ref.json", ref_json.clone());
    mem.insert("refs/tag.p%q/ref.json", ref_json.clone());
    mem.insert("refs/tag.a b/ref.json", ref_json.clone());
    // Planted objects that a nested key would reach.
    mem.insert("refs/branch.feature/x/ref.json", ref_json.clone());
    mem.insert("refs/tag.rel/1.0/ref.json", ref_json);
    let backing = recording(mem);
    let limits = ReadLimits::default();
    let resolve = |r: &str| {
        run(IcechunkStore::resolve(
            &backing,
            &r.parse().unwrap(),
            &limits,
        ))
    };
    for r in ["branch:a..b", "tag:p%q", "tag:a b"] {
        assert_eq!(resolve(r).unwrap().as_str(), id, "{r}");
    }
    backing.take_calls();
    for r in ["branch:feature/x", "tag:rel/1.0", "branch:a\\b"] {
        let err = resolve(r).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput, "{r}: {err}");
    }
    // Only the v2 `repo` probe happens before the name is refused.
    assert!(!touches(&backing.take_calls(), "refs/"));
}

#[test]
fn array_zarr_json_preserves_user_data_bytes_verbatim() {
    const HUGE: &str = "123456789012345678901234567890";
    let snap = [5u8; 12];
    let complete = format!(
        "{{\n  \"zarr_format\": 3,\n  \"node_type\": \"array\",\n  \"shape\": [4],\n  \"data_type\": \"uint8\",\n  \"chunk_grid\": {{\"name\": \"regular\", \"configuration\": {{\"chunk_shape\": [2]}}}},\n  \"chunk_key_encoding\": {{\"name\": \"default\", \"configuration\": {{\"separator\": \"/\"}}}},\n  \"fill_value\": 0,\n  \"codecs\": [{{\"name\": \"bytes\"}}],\n  \"attributes\": {{\"huge\": {HUGE}, \"neg\": -{HUGE}, \"exp\": 1.50e+300, \"esc\": \"\\u00e9\"}},\n  \"dimension_names\": [\"x\"]\n}}\n"
    );
    // The same document missing every key Icechunk may omit from `user_data`.
    let partial = br#"{"data_type":"uint8","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2]}},"fill_value":0,"codecs":[{"name":"bytes"}],"attributes":{"huge":123456789012345678901234567890}}"#;
    let mut mem = MemoryStore::new();
    mem.insert(
        format!("snapshots/{}", encode_crockford(&snap)),
        build_test_snapshot(
            snap,
            format!(r#"{{"zarr_format":3,"node_type":"group","attributes":{{"huge":{HUGE}}}}}"#)
                .as_bytes(),
            &[
                TestArraySpec {
                    node_id: [1; 8],
                    path: "/full".into(),
                    zarr_json: complete.clone().into_bytes(),
                    shape: vec![(4, 2)],
                    dim_names: vec!["x".into()],
                    manifests: vec![],
                },
                TestArraySpec {
                    node_id: [2; 8],
                    path: "/partial".into(),
                    zarr_json: partial.to_vec(),
                    shape: vec![(4, 2)],
                    dim_names: vec!["x".into()],
                    manifests: vec![],
                },
            ],
        ),
    );
    let store = open(IcechunkStore::builder(mem).version(snapshot_ref(&snap))).unwrap();

    // Complete `user_data` is served bit for bit, like Icechunk's own store.
    assert_eq!(
        get(&store, "full/zarr.json").unwrap().unwrap(),
        complete.as_bytes()
    );
    // Missing keys are spliced in front; every original byte follows unchanged.
    let got = get(&store, "partial/zarr.json").unwrap().unwrap();
    let head = br#"{"zarr_format":3,"node_type":"array","shape":[4],"dimension_names":["x"],"#;
    assert_eq!(&got[..head.len()], head);
    assert_eq!(&got[head.len()..], &partial[1..]);
    let doc: Value = serde_json::from_slice(&got).unwrap();
    assert_eq!(doc["shape"], serde_json::json!([4]));
    assert_eq!(doc["node_type"], "array");

    // Group attributes keep their exact JSON text too.
    let root = String::from_utf8(get(&store, "zarr.json").unwrap().unwrap()).unwrap();
    assert_eq!(
        root,
        format!(r#"{{"attributes":{{"huge":{HUGE}}},"node_type":"group","zarr_format":3}}"#)
    );
    for key in ["full/zarr.json", "partial/zarr.json"] {
        let text = String::from_utf8(get(&store, key).unwrap().unwrap()).unwrap();
        assert!(text.contains(HUGE), "{key}: {text}");
        assert!(!text.contains("e+29"), "{key}: {text}");
    }
}

#[test]
fn group_zarr_json_keeps_raw_attribute_text_and_drops_other_members() {
    let huge = "123456789012345678901234567890";
    let text = |ud: &str| {
        let (_, bytes) = parse_group_meta(ud.as_bytes()).unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    };
    // Zarr v3 document: `attributes` is copied verbatim; `consolidated_metadata` (possibly stale
    // with respect to the snapshot) and other members are dropped, as before.
    assert_eq!(
        text(&format!(
            r#"{{"zarr_format":3,"node_type":"group","attributes":{{"b":{huge},"a":[1.0, 2e5]}},"consolidated_metadata":{{"kind":"inline","metadata":{{}}}}}}"#
        )),
        format!(
            r#"{{"attributes":{{"b":{huge},"a":[1.0, 2e5]}},"node_type":"group","zarr_format":3}}"#
        )
    );
    // Legacy attribute-only `user_data`: members sorted by key (as before), values verbatim.
    assert_eq!(
        text(&format!(
            r#"{{"z":{huge},"a":1.10,"consolidated_metadata":1}}"#
        )),
        format!(r#"{{"attributes":{{"a":1.10,"z":{huge}}},"node_type":"group","zarr_format":3}}"#)
    );
    // Duplicate members resolve last-wins, exactly like the parsed `GroupMeta`.
    let (meta, bytes) =
        parse_group_meta(br#"{"attributes":{"x":1},"attributes":{"x":2}}"#).unwrap();
    assert_eq!(meta.attributes["x"], 2);
    assert_eq!(
        &bytes[..],
        br#"{"attributes":{"x":2},"node_type":"group","zarr_format":3}"#
    );
    for empty in ["", "{}", r#"{"attributes":null}"#, r#"{"attributes":{}}"#] {
        assert_eq!(
            text(empty),
            r#"{"attributes":{},"node_type":"group","zarr_format":3}"#,
            "{empty:?}"
        );
    }
}

#[test]
fn splice_object_members_handles_empty_and_padded_objects() {
    let m = [("k", serde_json::json!(1))];
    let s = |t: &str, m: &[(&str, Value)]| {
        String::from_utf8(splice_object_members(t.as_bytes(), m).unwrap()).unwrap()
    };
    assert_eq!(s("{}", &m), r#"{"k":1}"#);
    assert_eq!(s(" { \n } ", &m), " {\"k\":1 \n } ");
    assert_eq!(s(" {\"a\":2}\n", &m), " {\"k\":1,\"a\":2}\n");
    assert_eq!(s(" {\"a\":2}\n", &[]), " {\"a\":2}\n");
    assert_eq!(
        s("{\"a\":2}", &[("q\"", serde_json::json!("x"))]),
        r#"{"q\"":"x","a":2}"#
    );
}

/// A container prefix that does not percent-decode (`%FF` is not UTF-8) must not survive
/// normalization verbatim: it would textually match the *decoded* form of
/// `file:///data/%25FF/blob.bin`, i.e. `file:///data/%FF/blob.bin`.
#[test]
fn undecodable_container_prefixes_are_dropped_not_kept_verbatim() {
    let declared = |p: &[&str]| VccPolicy::Declared(p.iter().map(|s| s.to_string()).collect());
    assert_eq!(declared(&["file:///data/%FF/"]).normalized(), declared(&[]));
    assert_eq!(
        declared(&[
            "file:///data/%FF/",
            "file:///ok/%20x/",
            "file:///a%2Fb/",
            "s3://b/%FF/"
        ])
        .normalized(),
        declared(&["file:///ok/ x/", "s3://b/%FF/"])
    );
    // Empty stays an explicit (deny-all) declaration; undeclared stays undeclared.
    assert_eq!(declared(&[]).normalized(), declared(&[]));
    assert_eq!(VccPolicy::Undeclared.normalized(), VccPolicy::Undeclared);

    let (snap, man, node) = ([31u8; 12], [32u8; 12], [33u8; 8]);
    let mut mem = simple_repo(
        snap,
        man,
        node,
        &[TestChunk::Virtual(
            vec![0, 0],
            "file:///data/%25FF/blob.bin".into(),
            0,
            2,
        )],
    );
    mem.insert("file:///data/%FF/blob.bin", vec![1, 2]);
    mem.insert(
        "config.yaml",
        b"virtual_chunk_containers:\n  - url_prefix: file:///data/%FF/\n".to_vec(),
    );
    let backing = recording(mem);
    let store = open(
        builder(&backing)
            .version(snapshot_ref(&snap))
            .endpoints(EndpointPolicy::default().local_targets(LocalTargets::AnyPath)),
    )
    .unwrap();
    backing.take_calls();
    assert_eq!(
        get(&store, "grp/a/c/0/0").unwrap_err().kind(),
        ErrorKind::Forbidden
    );
    assert!(!backing.take_calls().iter().any(is_external));
}

/// `serde_json::Value` cannot hold a 401-digit integer (beyond `f64::MAX`), and must not be
/// confused by an object keyed `"$serde_json::private::RawValue"`: both are ordinary JSON that
/// Icechunk serves verbatim, so arrays and groups must open and serve them unchanged.
#[test]
fn zarr_json_with_unrepresentable_numbers_and_raw_value_keys_opens_verbatim() {
    let big = format!("1{}", "0".repeat(400));
    let rv = r#"{"$serde_json::private::RawValue":"123"}"#;
    let attrs = format!(r#"{{"big":{big},"neg":-{big},"exp":1e400,"rv":{rv},"small":1}}"#);
    let snap = [34u8; 12];
    let array = format!(
        r#"{{"zarr_format":3,"node_type":"array","shape":[4],"data_type":"uint8","chunk_grid":{{"name":"regular","configuration":{{"chunk_shape":[2]}}}},"chunk_key_encoding":{{"name":"default"}},"fill_value":0,"codecs":[{{"name":"bytes"}}],"attributes":{attrs},"ext":{{"must_understand":false,"n":{big}}}}}"#
    );
    // Missing keys still get spliced in front of the untouched original text.
    let partial = format!(
        r#"{{"data_type":"uint8","chunk_grid":{{"name":"regular","configuration":{{"chunk_shape":[2]}}}},"fill_value":0,"codecs":[{{"name":"bytes"}}],"attributes":{attrs}}}"#
    );
    let group = format!(
        r#"{{"zarr_format":3,"node_type":"group","attributes":{attrs},"consolidated_metadata":{{"kind":"inline","metadata":{{"x":{big}}}}}}}"#
    );
    let mut mem = MemoryStore::new();
    mem.insert(
        format!("snapshots/{}", encode_crockford(&snap)),
        build_test_snapshot(
            snap,
            group.as_bytes(),
            &[
                TestArraySpec {
                    node_id: [1; 8],
                    path: "/full".into(),
                    zarr_json: array.clone().into_bytes(),
                    shape: vec![(4, 2)],
                    dim_names: vec![],
                    manifests: vec![],
                },
                TestArraySpec {
                    node_id: [2; 8],
                    path: "/partial".into(),
                    zarr_json: partial.clone().into_bytes(),
                    shape: vec![(4, 2)],
                    dim_names: vec![],
                    manifests: vec![],
                },
            ],
        ),
    );
    let store = open(IcechunkStore::builder(mem).version(snapshot_ref(&snap))).unwrap();
    let text = |key: &str| String::from_utf8(get(&store, key).unwrap().unwrap()).unwrap();

    assert_eq!(text("full/zarr.json"), array);
    let head = r#"{"zarr_format":3,"node_type":"array","shape":[4],"#;
    assert_eq!(
        text("partial/zarr.json"),
        format!("{head}{}", &partial[1..])
    );
    assert_eq!(
        text("zarr.json"),
        format!(r#"{{"attributes":{attrs},"node_type":"group","zarr_format":3}}"#)
    );

    // The typed views keep every representable attribute (the `RawValue`-keyed one as a
    // plain object) and leave out only the numbers `Value` cannot carry.
    let rv_val = serde_json::json!({"$serde_json::private::RawValue": "123"});
    let (group_meta, _) = parse_group_meta(group.as_bytes()).unwrap();
    let (array_meta, _) = synthesize_array_meta(array.as_bytes(), &[4], None).unwrap();
    for attrs in [&group_meta.attributes, &array_meta.attributes] {
        assert_eq!(attrs.keys().collect::<Vec<_>>(), ["rv", "small"]);
        assert_eq!(attrs["rv"], rv_val);
    }
    // The legacy attribute-only group form takes the same path.
    let (legacy, bytes) =
        parse_group_meta(format!(r#"{{"b":{big},"rv":{rv}}}"#).as_bytes()).unwrap();
    assert_eq!(legacy.attributes["rv"], rv_val);
    assert_eq!(
        String::from_utf8(bytes.to_vec()).unwrap(),
        format!(r#"{{"attributes":{{"b":{big},"rv":{rv}}},"node_type":"group","zarr_format":3}}"#)
    );
}

#[test]
fn malformed_or_too_deep_user_data_is_rejected() {
    let deep = format!(
        r#"{{"zarr_format":3,"attributes":{{"a":{}1{}}}}}"#,
        "[".repeat(200),
        "]".repeat(200)
    );
    let huge_deep = format!(r#"{{"attributes":{{"a":{}"#, "[".repeat(1_000_000));
    let bad: Vec<Vec<u8>> = [
        r#"{"attributes":{"a":1,}}"#,
        r#"{"attributes":{"a":1}} // c"#,
        "\u{feff}{}",
        "[]",
        r#"{"attributes":{"a":"\q"}}"#,
        r#"{"attributes":{"a":"open}}"#,
        r#"{"attributes":{"a":[1}}"#,
        r#"{"attributes":{"a":01}}"#,
        r#"{"attributes":{"a":1e}}"#,
        r#"{"consolidated_metadata":{"a":01},"zarr_format":3}"#,
        deep.as_str(),
        huge_deep.as_str(),
    ]
    .iter()
    .map(|s| s.as_bytes().to_vec())
    .chain([b"{\"attributes\":{\"a\":\"\xFF\"}}".to_vec()])
    .collect();
    for doc in &bad {
        let shown = String::from_utf8_lossy(doc);
        let shown = &shown[..shown.len().min(80)];
        assert_eq!(
            parse_group_meta(doc).unwrap_err().kind(),
            ErrorKind::InvalidMetadata,
            "group {shown}"
        );
        assert_eq!(
            synthesize_array_meta(doc, &[4], None).unwrap_err().kind(),
            ErrorKind::InvalidMetadata,
            "array {shown}"
        );
    }
}

// ============================================================================
// Spec-v2 compressed virtual chunk locations (zarr-virtual#83)
// ============================================================================

/// A manifest file exactly as `icechunk 2.4.1` wrote it (spec v2): twelve virtual refs to five
/// `s3://zv-fixture-bucket/zarr-virtual/issue-83/year=<2000 + i % 5>/part-<i % 5:05>.nc` objects
/// (`offset = 100 * i`, `length = 10 + i`), each location a Zstd frame compressed against the
/// manifest's 256-byte trained dictionary. Written with
/// `ManifestVirtualChunkLocationCompressionConfig(min_num_chunks=4, dictionary_max_size_bytes=256,
/// dictionary_max_training_samples=64, compression_level=3)`; the defaults only differ in size
/// (compression from 1000 refs, 16 KiB dictionary).
const REAL_COMPRESSED_MANIFEST_HEX: &[&str] = &[
    "494345f09fa78a4348554e4b69632d322e342e312020202020202020202020202020202002020128b52ffd60c0044511",
    "00f699604600b1366b843b273293fd6ba60cc1e94f8034411a4a05ae0aae67c9eabb02c294f62c3e16bc6d177fc7389c",
    "64b28388d15df7b32f6b0b53bdd5cb5e874277899b75fab14dca144e0055004500aacc722a1caa0d2b6845adb5d26de8",
    "8d2cb4e0a8240504a7f27ac168166225c2b7c3e2651e6b4348503c94362e4e82a7ffa1a79a8b1c3c3220c080c5c0c00d",
    "2ebfe86d7be8d2a287b1b06af06f0135ba9409edd05643a15632a7efde7b3b72142f78dfbd2805a3c8cae07da98e55ba",
    "5c2d2f462cc9b135d38da348e3912c98d59f4d351c5831c53e98626107d1667a30020441301441d0c18b052459987135",
    "195733123e7525733231292974acb12431b45eba191acf4bf95c29a61faa023f1e0ad37ffa477e967ffb59ced347c484",
    "3fe769e929f954e76bc9d7d7d7180f4a3d08e74325d50c0f94ff2206a4d1157e92466092b6ce79e28322382508a037a6",
    "f903184071981db6ba982dbf47878df54c6fbe8501909aa33acf1ff3fb4238127f809313119b9f967b37108d9e7f3455",
    "01526247c4064ba8e14c6d8828282848f9e8f002119121f31220d35c0b321a1220615060e226be0926d8b003df58707e",
    "4305f7059d733d77c320fca9440a282d5b40c43d9c1517d9818c5e638892a4446076fc27c16bd65a95499a246038bca1",
    "7200b359120705135b9937ee9c558f7dca902dd0382841885ecdadf4032e869352d8eca86ae0e33510f20fe29b621dfe",
    "c38268110978b822435ab037f5af10cc2ea552279ab41baa0a",
];

fn real_compressed_manifest() -> Vec<u8> {
    let hex = REAL_COMPRESSED_MANIFEST_HEX.concat();
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

#[cfg(feature = "icechunk-dictionaries")]
fn real_location(i: u32) -> String {
    format!(
        "s3://zv-fixture-bucket/zarr-virtual/issue-83/year={}/part-{:05}.nc",
        2000 + i % 5,
        i % 5
    )
}

/// The dictionary and the compressed location of chunk `[i]`, lifted out of the real manifest.
fn real_dictionary_and_frames() -> (Vec<u8>, Vec<Vec<u8>>) {
    let (spec, decoded) =
        unwrap_icechunk_file(&real_compressed_manifest(), FILE_TYPE_MANIFEST, 1 << 20).unwrap();
    assert_eq!(spec, 2);
    let root = FbTable::root(&decoded).unwrap();
    let dictionary = root.get_bytes_vec(2).unwrap().unwrap().to_vec();
    let array = root.get_table_vec(1).unwrap().next().unwrap().unwrap();
    let mut frames = vec![Vec::new(); 12];
    for cref in array.get_table_vec(1).unwrap() {
        let cref = cref.unwrap();
        let i = cref.get_u32_vec_opt(0).unwrap().unwrap()[0] as usize;
        assert!(cref.get_str(5).unwrap().is_none(), "plain location present");
        frames[i] = cref.get_bytes_vec(8).unwrap().unwrap().to_vec();
    }
    (dictionary, frames)
}

#[cfg(feature = "icechunk-dictionaries")]
fn virtual_parts(chunk: &DecodedChunkRef) -> (&Arc<str>, u64, u64) {
    match chunk {
        DecodedChunkRef::Virtual {
            location,
            offset,
            length,
            checksum: None,
        } => (location.as_ref().unwrap(), *offset, *length),
        other => panic!("not a plain virtual ref: {other:?}"),
    }
}

/// Parse a one-array manifest of `chunks` with the given spec-v2 `extras`.
fn parse_compressed(
    chunks: &[TestChunk],
    extras: &IcechunkManifestExtras,
) -> Result<HashMap<Box<[u32]>, DecodedChunkRef>, Error> {
    let node = [7u8; 8];
    let raw = build_icechunk_manifest_with([9u8; 12], &[(node, chunks)], extras);
    parse_manifest_bytes(&raw, 8 << 20).map(|mut m| m.chunks.remove(&node).unwrap())
}

fn with_dictionary(dictionary: &[u8]) -> IcechunkManifestExtras {
    IcechunkManifestExtras {
        location_dictionary: Some(dictionary.to_vec()),
        compression_algorithm: None,
    }
}

/// Parse a manifest whose only chunk is the compressed location `frame`.
#[cfg(feature = "icechunk-dictionaries")]
fn parse_one_frame(frame: &[u8], dictionary: &[u8]) -> Result<String, Error> {
    let chunks = [TestChunk::VirtualCompressed(vec![0], frame.to_vec(), 3, 4)];
    let parsed = parse_compressed(&chunks, &with_dictionary(dictionary))?;
    let (location, offset, length) = virtual_parts(&parsed[&[0u32][..]]);
    assert_eq!((offset, length), (3, 4));
    Ok(location.to_string())
}

/// A multi-block Zstd frame with a `window_descriptor` byte and no declared content size.
fn zstd_windowed_frame(window_descriptor: u8, blocks: &[(u8, u32, &[u8])]) -> Vec<u8> {
    let mut out = vec![0x28, 0xB5, 0x2F, 0xFD, 0x00, window_descriptor];
    for (i, (block_type, size, body)) in blocks.iter().enumerate() {
        let last = u32::from(i + 1 == blocks.len());
        out.extend_from_slice(
            &((size << 3) | (u32::from(*block_type) << 1) | last).to_le_bytes()[..3],
        );
        out.extend_from_slice(body);
    }
    out
}

const BLOCK_RAW: u8 = 0;
const BLOCK_RLE: u8 = 1;

#[cfg(feature = "icechunk-dictionaries")]
#[test]
fn real_icechunk_2_4_1_compressed_locations_decode() {
    let parsed = parse_manifest_bytes(&real_compressed_manifest(), 1 << 20).unwrap();
    assert_eq!(parsed.chunks.len(), 1);
    let chunks = parsed.chunks.values().next().unwrap();
    assert_eq!(chunks.len(), 12);
    for i in 0..12u32 {
        let (location, offset, length) = virtual_parts(&chunks[&[i][..]]);
        assert_eq!(&**location, real_location(i), "chunk {i}");
        assert_eq!((offset, length), (100 * u64::from(i), 10 + u64::from(i)));
    }
    // Chunks in the same object compress to the same bytes and share one decoded string.
    let (a, _, _) = virtual_parts(&chunks[&[1u32][..]]);
    let (b, _, _) = virtual_parts(&chunks[&[6u32][..]]);
    assert!(Arc::ptr_eq(a, b));
}

#[cfg(feature = "icechunk-dictionaries")]
#[test]
fn compressed_locations_read_through_the_store_and_obey_containers() {
    let (dictionary, frames) = real_dictionary_and_frames();
    let (node, mid, snap) = ([3u8; 8], [4u8; 12], [5u8; 12]);
    // Chunk 0: a real dictionary-compressed `s3://` location. Chunk 1: a `file://` location
    // with an escaped space, which must be percent-decoded exactly like a plain one. Chunk 2:
    // outside every declared container.
    let chunks = [
        TestChunk::VirtualCompressed(vec![0], frames[0].clone(), 1, 2),
        TestChunk::VirtualCompressed(
            vec![1],
            zstd_raw_frame(b"file:///data/sp%20ace.bin", None),
            0,
            3,
        ),
        TestChunk::VirtualCompressed(
            vec![2],
            zstd_raw_frame(b"s3://other-bucket/x.nc", None),
            0,
            1,
        ),
    ];
    let mut mem = MemoryStore::new();
    mem.insert(
        format!("snapshots/{}", encode_crockford(&snap)),
        build_test_snapshot(
            snap,
            b"{}",
            &[TestArraySpec {
                node_id: node,
                path: "/v".into(),
                zarr_json: br#"{"data_type":"uint8","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1]}},"fill_value":0,"codecs":[{"name":"bytes"}]}"#
                    .to_vec(),
                shape: vec![(3, 3)],
                dim_names: vec![],
                manifests: vec![(mid, vec![(0, 3)])],
            }],
        ),
    );
    mem.insert(
        format!("manifests/{}", encode_crockford(&mid)),
        build_icechunk_manifest_with(mid, &[(node, &chunks)], &with_dictionary(&dictionary)),
    );
    mem.insert(real_location(0), b"0123456789".to_vec());
    mem.insert("file:///data/sp ace.bin", b"abcdef".to_vec());
    mem.insert("s3://other-bucket/x.nc", b"z".to_vec());
    let backing = recording(mem);
    let config = "virtual_chunk_containers:\n  - url_prefix: \"s3://zv-fixture-bucket/\"\n  - url_prefix: \"file:///data/\"\n";
    let store = open(
        builder(&backing)
            .version(snapshot_ref(&snap))
            .config_yaml(ConfigYaml::Bytes(config.as_bytes()))
            .endpoints(EndpointPolicy::default().local_targets(LocalTargets::AnyPath)),
    )
    .unwrap();
    backing.take_calls();

    let mut out = Vec::new();
    run(store.resolve_coords_batch("v", &[[0], [1]], &mut out)).unwrap();
    assert_eq!(
        out,
        [
            resolve_key(&store, "v/c/0").unwrap(),
            resolve_key(&store, "v/c/1").unwrap()
        ]
    );
    let denied = run(store.resolve_coords_batch("v", &[[2]], &mut out)).unwrap_err();
    let single = resolve_key(&store, "v/c/2").unwrap_err();
    assert_eq!((denied.kind(), denied.key()), (single.kind(), single.key()));

    assert_eq!(get(&store, "v/c/0").unwrap(), Some(b"12".to_vec()));
    assert_eq!(get(&store, "v/c/1").unwrap(), Some(b"abc".to_vec()));
    let targets: Vec<String> = backing
        .take_calls()
        .iter()
        .filter(|c| is_external(c))
        .map(|c| c.target().to_string())
        .collect();
    assert_eq!(
        targets,
        [real_location(0), "file:///data/sp ace.bin".to_string()]
    );

    assert_eq!(
        get(&store, "v/c/2").unwrap_err().kind(),
        ErrorKind::Forbidden
    );
    assert!(!backing.take_calls().iter().any(is_external));
}

#[cfg(feature = "icechunk-dictionaries")]
#[test]
fn compressed_location_frames_may_omit_the_dictionary_id() {
    let (dictionary, frames) = real_dictionary_and_frames();
    let id = u32::from_le_bytes(dictionary[4..8].try_into().unwrap());
    // The real frames name the dictionary; Zstd also accepts frames that do not.
    assert_eq!(&frames[0][5..9], &id.to_le_bytes());
    assert_eq!(
        parse_one_frame(&frames[0], &dictionary).unwrap(),
        real_location(0)
    );
    for named in [None, Some(id)] {
        let frame = zstd_raw_frame(b"s3://bucket/plain.nc", named);
        assert_eq!(
            parse_one_frame(&frame, &dictionary).unwrap(),
            "s3://bucket/plain.nc"
        );
    }
    // Concatenated and skippable frames decode like `ZSTD_decompress`.
    let mut multi = zstd_raw_frame(b"s3://bucket/", None);
    multi.extend_from_slice(&[0x50, 0x2A, 0x4D, 0x18, 3, 0, 0, 0, 1, 2, 3]);
    multi.extend_from_slice(&zstd_raw_frame(b"two.nc", Some(id)));
    assert_eq!(
        parse_one_frame(&multi, &dictionary).unwrap(),
        "s3://bucket/two.nc"
    );

    // A frame compressed against some other dictionary is refused, not misdecoded.
    let other = zstd_raw_frame(b"s3://bucket/plain.nc", Some(id ^ 1));
    let err = parse_one_frame(&other, &dictionary).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidMetadata, "{err}");
}

#[cfg(feature = "icechunk-dictionaries")]
#[test]
fn compressed_location_frames_must_match_their_declared_content_size() {
    let (dictionary, _) = real_dictionary_and_frames();
    let location = b"s3://bucket/x.nc";
    let parse = |frame: &[u8]| parse_one_frame(frame, &dictionary);
    let rejected = |frame: &[u8]| {
        let err = parse(frame).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidMetadata, "{err}");
        err.to_string()
    };

    // Single-segment frame: byte 5 is the 1-byte Frame_Content_Size.
    let good = zstd_raw_frame(location, None);
    assert_eq!(good[5] as usize, location.len());
    assert_eq!(parse(&good).unwrap(), "s3://bucket/x.nc");
    // (Declaring less also shrinks a single-segment frame's window, which Zstd refuses first.)
    for declared in [0, good[5] - 1, good[5] + 1, 255] {
        let mut bad = good.clone();
        bad[5] = declared;
        let message = rejected(&bad);
        assert!(
            declared < good[5] || message.contains("content bytes but decodes to 16"),
            "{message}"
        );
    }

    // Windowed frame with a 4-byte Frame_Content_Size (descriptor flag 2).
    let windowed = |declared: u32| {
        let mut frame = vec![0x28, 0xB5, 0x2F, 0xFD, 0x80, 0x08];
        frame.extend_from_slice(&declared.to_le_bytes());
        frame.extend_from_slice(&((location.len() as u32) << 3 | 1).to_le_bytes()[..3]);
        frame.extend_from_slice(location);
        frame
    };
    assert_eq!(parse(&windowed(16)).unwrap(), "s3://bucket/x.nc");
    for declared in [0, 15, 17, u32::MAX] {
        let message = rejected(&windowed(declared));
        assert!(
            message.contains(&format!(
                "declares {declared} content bytes but decodes to 16"
            )),
            "{message}"
        );
    }

    // Each concatenated frame is held to its own declaration.
    let mut two = good.clone();
    two.extend_from_slice(&windowed(17));
    rejected(&two);
    // A frame that declares nothing has nothing to contradict.
    let undeclared = zstd_windowed_frame(0x08, &[(BLOCK_RAW, 16, location)]);
    assert_eq!(parse(&undeclared).unwrap(), "s3://bucket/x.nc");
}

#[cfg(feature = "icechunk-dictionaries")]
#[test]
fn compressed_location_content_checksums_are_verified() {
    let (dictionary, _) = real_dictionary_and_frames();
    let parse = |frame: &[u8]| parse_one_frame(frame, &dictionary);
    let rejected = |frame: &[u8]| {
        let err = parse(frame).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidMetadata, "{err}");
    };

    // `printf 's3://bucket/x.nc' | zstd --check` (libzstd 1.5), with only the window
    // descriptor lowered to fit the location window cap: the checksum covers content alone.
    let mut good = vec![0x28, 0xB5, 0x2F, 0xFD, 0x04, 0x08, 0x81, 0x00, 0x00];
    good.extend_from_slice(b"s3://bucket/x.nc");
    good.extend_from_slice(&[0xE9, 0x6D, 0xB0, 0x85]);
    assert_eq!(parse(&good).unwrap(), "s3://bucket/x.nc");

    // Any wrong checksum, and any content the checksum does not describe.
    let n = good.len();
    for i in n - 4..n {
        for flip in [0x01, 0x80, 0xFF] {
            let mut bad = good.clone();
            bad[i] ^= flip;
            let err = parse(&bad).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidMetadata, "{err}");
            assert!(
                err.to_string().contains("content checksum mismatch"),
                "{err}"
            );
        }
    }
    let mut bad = good.clone();
    bad[n - 5] = b'x'; // "s3://bucket/x.nx": still a valid location, but not the one written
    assert!(parse(&bad).unwrap_err().to_string().contains("checksum"));
    // A missing or truncated checksum.
    for cut in 1..=4 {
        rejected(&good[..n - cut]);
    }

    // Checked per frame: a good frame does not vouch for a bad one, in either order, and the
    // hash restarts for every frame (also across a skippable one).
    let mut corrupt = good.clone();
    corrupt[n - 1] ^= 0xFF;
    rejected(&[&good[..], &corrupt[..]].concat());
    rejected(&[&corrupt[..], &good[..]].concat());
    let skippable = [0x50, 0x2A, 0x4D, 0x18, 3, 0, 0, 0, 1, 2, 3];
    assert_eq!(
        parse(&[&good[..], &skippable[..], &good[..]].concat()).unwrap(),
        "s3://bucket/x.ncs3://bucket/x.nc"
    );
    // Declared size and checksum together (single segment, descriptor 0x24).
    let mut both = vec![0x28, 0xB5, 0x2F, 0xFD, 0x24, 16, 0x81, 0x00, 0x00];
    both.extend_from_slice(b"s3://bucket/x.nc");
    both.extend_from_slice(&[0xE9, 0x6D, 0xB0, 0x85]);
    assert_eq!(parse(&both).unwrap(), "s3://bucket/x.nc");
    both[n - 1] ^= 1;
    rejected(&both);
}

#[test]
fn compressed_locations_need_a_usable_dictionary() {
    let (dictionary, frames) = real_dictionary_and_frames();
    let chunks = [TestChunk::VirtualCompressed(
        vec![0],
        frames[0].clone(),
        0,
        1,
    )];
    let parse = |location_dictionary: Option<Vec<u8>>, compression_algorithm| {
        parse_compressed(
            &chunks,
            &IcechunkManifestExtras {
                location_dictionary,
                compression_algorithm,
            },
        )
        .map(|_| ())
    };
    let kind = |r: Result<(), Error>| r.unwrap_err().kind();
    for algorithm in [None, Some(1)] {
        let result = parse(Some(dictionary.clone()), algorithm);
        #[cfg(feature = "icechunk-dictionaries")]
        result.unwrap();
        #[cfg(not(feature = "icechunk-dictionaries"))]
        {
            let err = result.unwrap_err();
            assert_eq!(err.kind(), ErrorKind::Unsupported);
            assert!(err.message().contains("icechunk-dictionaries"));
        }
    }
    // No dictionary, or a manifest that says its locations are not compressed.
    assert_eq!(kind(parse(None, None)), ErrorKind::InvalidMetadata);
    assert_eq!(kind(parse(None, Some(1))), ErrorKind::InvalidMetadata);
    assert_eq!(
        kind(parse(Some(dictionary.clone()), Some(0))),
        ErrorKind::InvalidMetadata
    );
    // A compression algorithm from some later spec.
    assert_eq!(
        kind(parse(Some(dictionary.clone()), Some(2))),
        ErrorKind::Unsupported
    );
    // Raw-content dictionaries (no Zstd dictionary magic) are not something Icechunk writes.
    assert_eq!(
        kind(parse(Some(b"s3://bucket/raw-content".to_vec()), None)),
        ErrorKind::Unsupported
    );
    assert_eq!(
        kind(parse(Some(Vec::new()), None)),
        ErrorKind::InvalidMetadata
    );
    // Oversized dictionary: refused by size before it is even parsed.
    let mut huge = dictionary.clone();
    huge.resize(MAX_LOCATION_DICTIONARY_BYTES + 1, b'a');
    let err = parse(Some(huge), None).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err}");
    assert_eq!(
        err.limit_exceeded(),
        Some((
            MAX_LOCATION_DICTIONARY_BYTES as u64 + 1,
            MAX_LOCATION_DICTIONARY_BYTES as u64
        ))
    );

    // An unused, even unusable, dictionary costs nothing: it is only built for a compressed ref.
    let plain = [TestChunk::Virtual(vec![0], "s3://bucket/k".into(), 0, 1)];
    for extras in [
        with_dictionary(b"garbage"),
        IcechunkManifestExtras {
            location_dictionary: None,
            compression_algorithm: Some(9),
        },
    ] {
        parse_compressed(&plain, &extras).unwrap();
    }

    // A ref carrying both a plain and a compressed location is ambiguous.
    let mut fb = FbBuilder::new();
    let (ip, lp, cp) = (
        fb.push_u32_vec(&[0]),
        fb.push_str("s3://bucket/k"),
        fb.push_bytes(&frames[0]),
    );
    let cref = fb.push_table(
        9,
        &[
            (0, FbField::Offset(ip)),
            (5, FbField::Offset(lp)),
            (8, FbField::Offset(cp)),
        ],
    );
    let crefs = fb.push_offset_vec(&[cref]);
    let arr = fb.push_table(
        2,
        &[(0, FbField::Inline(&[7u8; 8])), (1, FbField::Offset(crefs))],
    );
    let arrs = fb.push_offset_vec(&[arr]);
    let dict = fb.push_bytes(&dictionary);
    let root = fb.push_table(
        3,
        &[
            (0, FbField::Inline(&[9u8; 12])),
            (1, FbField::Offset(arrs)),
            (2, FbField::Offset(dict)),
        ],
    );
    let raw = wrap_icechunk_binary(FILE_TYPE_MANIFEST, true, &fb.finish(root));
    let err = parse_manifest_bytes(&raw, 1 << 20).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidMetadata);
    assert!(
        err.message().contains("multiple conflicting payloads"),
        "{err}"
    );
}

#[cfg(feature = "icechunk-dictionaries")]
#[test]
fn hostile_compressed_locations_are_bounded_and_never_panic() {
    let (dictionary, frames) = real_dictionary_and_frames();
    let kind = |frame: &[u8]| parse_one_frame(frame, &dictionary).map_err(|e| e.kind());

    // Decoded length: 1024 bytes is the longest location, as in Icechunk.
    let exact = vec![b'a'; MAX_COMPRESSED_LOCATION_BYTES];
    let window_2k = 0x08;
    let frame = zstd_windowed_frame(window_2k, &[(BLOCK_RAW, 1024, &exact)]);
    assert_eq!(kind(&frame).unwrap().len(), 1024);
    let frame = zstd_windowed_frame(
        window_2k,
        &[(BLOCK_RAW, 1024, &exact), (BLOCK_RAW, 1, b"a")],
    );
    assert_eq!(kind(&frame), Err(ErrorKind::LimitExceeded));
    let err = parse_one_frame(&frame, &dictionary).unwrap_err();
    assert_eq!(err.limit_exceeded(), Some((1025, 1024)));
    // Two frames that only overflow together.
    let mut two = zstd_windowed_frame(window_2k, &[(BLOCK_RAW, 1024, &exact)]);
    two.extend_from_slice(&zstd_raw_frame(b"a", None));
    assert_eq!(kind(&two), Err(ErrorKind::LimitExceeded));

    // Decompression bombs: 4 bytes per 128 KiB run-length block. Cut off after the first
    // block that pushes the output past the (128 KiB) window, long before the 2 GiB it claims.
    let window_128k = 0x38;
    let bomb: Vec<(u8, u32, &[u8])> = vec![(BLOCK_RLE, 128 * 1024, b"a"); 16 * 1024];
    let started = std::time::Instant::now();
    assert_eq!(
        kind(&zstd_windowed_frame(window_128k, &bomb)),
        Err(ErrorKind::LimitExceeded)
    );
    assert!(started.elapsed() < std::time::Duration::from_secs(5));
    // The same within the largest accepted window (1 MiB).
    let window_1m = 0x50;
    assert_eq!(
        kind(&zstd_windowed_frame(window_1m, &bomb)),
        Err(ErrorKind::LimitExceeded)
    );
    // A window above the cap is refused before anything is allocated for it.
    for window in [0x58, 0xF8] {
        let frame = zstd_windowed_frame(window, &[(BLOCK_RAW, 1, b"a")]);
        assert_eq!(
            kind(&frame),
            Err(ErrorKind::InvalidMetadata),
            "window {window:#x}"
        );
    }

    // Not UTF-8, not Zstd, empty frame list.
    assert_eq!(
        kind(&zstd_raw_frame(&[b's', 0xFF, 0xFE], None)),
        Err(ErrorKind::InvalidMetadata)
    );
    assert_eq!(
        kind(b"s3://bucket/not-compressed"),
        Err(ErrorKind::InvalidMetadata)
    );
    assert_eq!(
        kind(&[0x28, 0xB5, 0x2F, 0xFD]),
        Err(ErrorKind::InvalidMetadata)
    );
    assert_eq!(
        kind(&[0x50, 0x2A, 0x4D, 0x18, 0xFF, 0xFF, 0xFF, 0xFF]),
        Err(ErrorKind::InvalidMetadata)
    );
    assert_eq!(kind(b"").unwrap(), "");

    // Every truncation and every single-byte corruption of a real frame, and of the real
    // dictionary: an error or some other string, never a panic and never an oversized string.
    let real = &frames[0];
    for cut in 0..real.len() {
        assert_eq!(kind(&real[..cut]).is_ok(), cut == 0, "frame cut at {cut}");
    }
    for i in 0..real.len() {
        for flip in [0x01, 0x10, 0x80, 0xFF] {
            let mut bad = real.clone();
            bad[i] ^= flip;
            if let Ok(location) = kind(&bad) {
                assert!(location.len() <= MAX_COMPRESSED_LOCATION_BYTES);
            }
        }
    }
    for cut in 0..dictionary.len() {
        if let Ok(location) = parse_one_frame(real, &dictionary[..cut]) {
            assert!(
                location.len() <= MAX_COMPRESSED_LOCATION_BYTES,
                "dictionary cut at {cut}"
            );
        }
    }
    for i in 0..dictionary.len() {
        let mut bad = dictionary.clone();
        bad[i] ^= 0xFF;
        if let Ok(location) = parse_one_frame(real, &bad) {
            assert!(
                location.len() <= MAX_COMPRESSED_LOCATION_BYTES,
                "dictionary byte {i}"
            );
        }
    }
}

#[cfg(feature = "icechunk-dictionaries")]
#[test]
fn compressed_location_decoding_work_is_budgeted() {
    let (dictionary, frames) = real_dictionary_and_frames();
    let mut decoder = LocationDecoder::new(&dictionary, 1).unwrap();
    assert_eq!(
        decoder.work_left,
        LOCATION_DICTIONARY_WORK_PER_MANIFEST_BYTE
    );
    // Budget for exactly three primings of the 256-byte dictionary.
    assert_eq!(dictionary.len(), 256);
    (decoder.work_left, decoder.work_cap) = (3 * 256, 3 * 256);
    // Twelve refs, five distinct: repeats are served from the cache and cost nothing.
    for round in 0..3 {
        for i in [0usize, 5, 10, 1, 6, 11, 2, 7] {
            let location = decoder.decode(&frames[i]).unwrap();
            assert_eq!(&*location, real_location(i as u32), "round {round}");
        }
    }
    let err = decoder.decode(&frames[3]).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err}");
    assert!(err.message().contains("decoding work"), "{err}");
    // Already-decoded locations still resolve.
    assert_eq!(&*decoder.decode(&frames[0]).unwrap(), real_location(0));

    // The budget scales with `ReadLimits::max_manifest_bytes`, and saturates.
    let roomy = LocationDecoder::new(&dictionary, usize::MAX).unwrap();
    assert_eq!(roomy.work_left, u64::MAX);
}

#[test]
fn coordinate_batches_match_single_resolutions() {
    fn check<const N: usize>() {
        let (snap, man, node) = ([1; 12], [2; 12], [3; 8]);
        let mut mem = MemoryStore::new();
        let metadata = serde_json::json!({
            "data_type":"uint8", "fill_value":0, "codecs":[{"name":"bytes"}],
            "chunk_grid":{"name":"regular","configuration":{"chunk_shape":vec![2; N]}}
        });
        let spec = TestArraySpec {
            path: "/a".into(),
            node_id: node,
            zarr_json: serde_json::to_vec(&metadata).unwrap(),
            shape: vec![(9, 5); N],
            dim_names: (0..N).map(|i| format!("x{i}")).collect(),
            manifests: vec![(man, vec![(0, 5); N])],
        };
        mem.insert(
            format!("snapshots/{}", encode_crockford(&snap)),
            build_test_snapshot(snap, b"{}", &[spec]),
        );
        let edge = std::array::from_fn::<_, N, _>(|i| 4 - i as u64);
        mem.insert(
            format!("manifests/{}", encode_crockford(&man)),
            build_test_manifest(
                man,
                node,
                &[
                    TestChunk::Inline(vec![0; N], vec![]),
                    TestChunk::Native(vec![1; N], [4; 12], 77, 13),
                    TestChunk::Virtual(vec![2; N], "s3://bucket/a".into(), 90, 0),
                    TestChunk::Virtual(
                        edge.map(|v| v as u32).to_vec(),
                        "file:///a%20b".into(),
                        12,
                        8,
                    ),
                ],
            ),
        );
        let store = open(
            IcechunkStore::builder(mem)
                .version(snapshot_ref(&snap))
                .undeclared_containers(UndeclaredContainers::EndpointPolicyOnly),
        )
        .unwrap();
        let mut out = Vec::new();
        let coords = [edge, [3; N], [1; N], [0; N], [2; N], edge];
        run(store.resolve_coords_batch("/a/", &coords, &mut out)).unwrap();
        let expected: Vec<_> = coords
            .iter()
            .map(|c| {
                let key = store
                    .hierarchy()
                    .chunk_key("a", &c.map(|v| v as usize))
                    .unwrap();
                resolve_key(&store, &key).unwrap()
            })
            .collect();
        assert_eq!(out, expected);
        assert_eq!(out.iter().flatten().count(), 5);
        run(store.resolve_coords_batch::<N>("a", &[], &mut out)).unwrap();
        assert!(out.is_empty());
        for (path, pos) in [("a", 5), ("a", u64::MAX), ("absent", 0)] {
            assert_eq!(
                run(store.resolve_coords_batch(path, &[[pos; N]], &mut out))
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidInput
            );
        }
        assert_eq!(
            run(store.resolve_coords_batch("a", &[[]], &mut out))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    check::<1>();
    check::<2>();
    check::<3>();
    check::<4>();
}

#[test]
fn float64_fill_roundtrip() {
    use crate::testutil::{assert_fill_bits, float64_fills};

    let id = [1; 12];
    for fill in float64_fills() {
        let snapshot = build_test_snapshot(
            id,
            br#"{"attributes":{}}"#,
            &[TestArraySpec {
                node_id: [1; 8],
                path: "/a".into(),
                zarr_json: serde_json::to_vec(&serde_json::json!({
                    "data_type": "float64",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1]}},
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "fill_value": fill
                }))
                .unwrap(),
                shape: vec![(1, 1)],
                dim_names: vec!["x".into()],
                manifests: vec![],
            }],
        );
        let mut backing = MemoryStore::new();
        backing.insert(format!("snapshots/{}", encode_crockford(&id)), snapshot);
        let store =
            open(IcechunkStore::builder(Arc::new(backing)).version(snapshot_ref(&id))).unwrap();
        assert_fill_bits(store.hierarchy().array("a").unwrap(), fill);
        let bytes = get(&store, "a/zarr.json").unwrap().unwrap();
        assert_fill_bits(&ArrayMeta::from_v3(&bytes).unwrap(), fill);
    }
}

fn minimal_array_json() -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1]}},
        "codecs": [{"name": "bytes"}],
        "fill_value": 0
    }))
    .unwrap()
}

#[test]
fn snapshot_structural_and_parsed_metadata_limits_are_enforced() {
    let snap_id = [10u8; 12];
    let zarr_json = minimal_array_json();
    let specs: Vec<TestArraySpec> = (0..4u8)
        .map(|i| TestArraySpec {
            node_id: [i + 1; 8],
            path: format!("/arr{i}"),
            zarr_json: zarr_json.clone(),
            shape: vec![(10, 10)],
            dim_names: vec!["x".into()],
            manifests: vec![([i + 10; 12], vec![(0, 5)]), ([i + 20; 12], vec![(5, 10)])],
        })
        .collect();
    // Root group + 4 arrays = 5 nodes; 4 * 2 = 8 manifest refs.
    let snap = build_test_snapshot(snap_id, br#"{"attributes":{}}"#, &specs);
    let mut mem = MemoryStore::new();
    mem.insert(format!("snapshots/{}", encode_crockford(&snap_id)), snap);
    let rec = recording(mem);

    // 1. max_snapshot_nodes
    let err = open(
        builder(&rec)
            .version(snapshot_ref(&snap_id))
            .limits(ReadLimits::default().with_max_snapshot_nodes(Some(4))),
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");
    assert_eq!(err.limit_exceeded(), Some((5, 4)));

    // 2. max_snapshot_manifest_refs
    let err = open(
        builder(&rec)
            .version(snapshot_ref(&snap_id))
            .limits(ReadLimits::default().with_max_snapshot_manifest_refs(Some(7))),
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");
    assert_eq!(err.limit_exceeded(), Some((8, 7)));

    // 3. Exact structural limits succeed and report retained snapshot metadata bytes.
    let store = open(
        builder(&rec).version(snapshot_ref(&snap_id)).limits(
            ReadLimits::default()
                .with_max_snapshot_nodes(Some(5))
                .with_max_snapshot_manifest_refs(Some(8)),
        ),
    )
    .unwrap();
    let snap_bytes = store.snapshot_metadata_bytes();
    assert!(snap_bytes > store.hierarchy().retained_bytes());
    assert_eq!(store.retained_metadata_bytes(), snap_bytes);
    assert_eq!(store.cached_manifest_bytes(), 0);
    assert_eq!(store.cached_manifest_count(), 0);

    // 4. Tight max_parsed_metadata_bytes fails before completing snapshot open.
    let err = open(
        builder(&rec)
            .version(snapshot_ref(&snap_id))
            .limits(ReadLimits::default().with_max_parsed_metadata_bytes(Some(snap_bytes / 2))),
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");

    // Exact budget succeeds.
    assert!(
        open(
            builder(&rec)
                .version(snapshot_ref(&snap_id))
                .limits(ReadLimits::default().with_max_parsed_metadata_bytes(Some(snap_bytes)),),
        )
        .is_ok()
    );
}

#[test]
fn alias_heavy_snapshot_and_manifest_respect_parsed_metadata_budget() {
    // Build a FlatBuffer snapshot where 64 distinct array nodes alias ONE 4 KiB user_data
    // byte vector (tiny raw FlatBuffer, ~512 KiB owned expansion across nodes + hierarchy).
    let snap_id = [21u8; 12];
    let big_user_data = serde_json::to_vec(&serde_json::json!({
        "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1]}},
        "codecs": [{"name": "bytes"}],
        "fill_value": 0,
        "attributes": { "pad": "A".repeat(4096) }
    }))
    .unwrap();

    let mut fb = FbBuilder::new();
    let shared_ud = fb.push_bytes(&big_user_data);
    let dim_bytes = {
        let mut b = [0u8; 16];
        b[0..8].copy_from_slice(&1u64.to_le_bytes());
        b[8..12].copy_from_slice(&1u32.to_le_bytes());
        b
    };
    let shape_vec = fb.push_struct_vec(&[dim_bytes.as_slice()]);
    let empty_vec = fb.push_offset_vec(&[]);
    let shared_arr_data = fb.push_table(
        3,
        &[
            (0, FbField::Offset(shape_vec)),
            (1, FbField::Offset(empty_vec)),
            (2, FbField::Offset(empty_vec)),
        ],
    );
    let mut node_tabs = Vec::new();
    for i in 0..64u8 {
        let p = fb.push_str(&format!("/n{i}"));
        let nid = [i; 8];
        node_tabs.push(fb.push_table(
            5,
            &[
                (0, FbField::Inline(&nid)),
                (1, FbField::Offset(p)),
                (2, FbField::Offset(shared_ud)),
                (3, FbField::U8(1)),
                (4, FbField::Offset(shared_arr_data)),
            ],
        ));
    }
    let nodes_vec = fb.push_offset_vec(&node_tabs);
    let root = fb.push_table(
        3,
        &[
            (0, FbField::Inline(&snap_id)),
            (2, FbField::Offset(nodes_vec)),
        ],
    );
    let snap_raw = wrap_icechunk_binary(FILE_TYPE_SNAPSHOT, true, &fb.finish(root));
    assert!(
        snap_raw.len() < 4096,
        "aliased snapshot should be tiny on disk ({})",
        snap_raw.len()
    );

    let err = parse_snapshot_bytes_with_limits(
        &snap_raw,
        &ReadLimits::default().with_max_parsed_metadata_bytes(Some(64 * 1024)),
        0,
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");

    // Manifest with 128 chunks: enforce max_manifest_chunk_refs and max_parsed_metadata_bytes.
    let man_id = [22u8; 12];
    let node_id = [1u8; 8];
    let chunks: Vec<TestChunk> = (0..128u32)
        .map(|i| {
            TestChunk::Virtual(
                vec![i],
                "https://cdn.example/shared.nc".into(),
                u64::from(i) * 8,
                8,
            )
        })
        .collect();
    let man_raw = build_test_manifest(man_id, node_id, &chunks);

    let err = parse_manifest_bytes_with_limits(
        &man_raw,
        &ReadLimits::default().with_max_manifest_chunk_refs(Some(100)),
        None,
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");
    assert_eq!(err.limit_exceeded(), Some((128, 100)));

    let err =
        parse_manifest_bytes_with_limits(&man_raw, &ReadLimits::default(), Some(1024)).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");
}

#[test]
fn shared_inline_backing_buffer_is_charged_once_and_small_slice_charges_full_buffer() {
    let node_id = [3u8; 8];
    let shared_payload = Arc::new(vec![0xABu8; 64 * 1024]);
    let shared_chunks: Vec<TestChunk> = (0..100u32)
        .map(|i| TestChunk::InlineShared(vec![i], Arc::clone(&shared_payload)))
        .collect();
    let shared_man = build_test_manifest([30u8; 12], node_id, &shared_chunks);

    // 100 chunks aliasing one 64 KiB inline buffer must charge the backing buffer ONCE (~64 KiB
    // + map entries), NOT 100 * 64 KiB = 6.4 MiB.
    let parsed_shared =
        parse_manifest_bytes_with_limits(&shared_man, &ReadLimits::default(), Some(256 * 1024))
            .unwrap();
    assert!(
        parsed_shared.retained_bytes >= 64 * 1024,
        "must charge shared backing buffer at least once, got {}",
        parsed_shared.retained_bytes
    );
    assert!(
        parsed_shared.retained_bytes < 128 * 1024,
        "must not charge shared backing buffer per ref, got {}",
        parsed_shared.retained_bytes
    );
    // A budget smaller than the backing buffer must fail.
    let err =
        parse_manifest_bytes_with_limits(&shared_man, &ReadLimits::default(), Some(32 * 1024))
            .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");

    // A manifest containing one tiny 4-byte inline chunk alongside a large virtual-chunk padding
    // string retains the entire decoded FlatBuffer backing allocation via `Bytes::slice_ref`,
    // so retained_bytes must include the full decoded buffer size.
    let tiny_inline_plus_pad = build_test_manifest(
        [31u8; 12],
        node_id,
        &[
            TestChunk::Inline(vec![0], b"tiny".to_vec()),
            TestChunk::Virtual(
                vec![1],
                format!("https://cdn.example/{}", "x".repeat(48 * 1024)),
                0,
                4,
            ),
        ],
    );
    let parsed_tiny =
        parse_manifest_bytes_with_limits(&tiny_inline_plus_pad, &ReadLimits::default(), None)
            .unwrap();
    assert!(
        parsed_tiny.retained_bytes >= 96 * 1024,
        "tiny inline slice must charge full decoded buffer + interned URI, got {}",
        parsed_tiny.retained_bytes
    );

    // By contrast, a manifest with NO inline chunks drops the decoded FlatBuffer at the end of
    // parsing, so retained_bytes only accounts for the owned map and interned URI.
    let no_inline = build_test_manifest(
        [32u8; 12],
        node_id,
        &[TestChunk::Virtual(
            vec![1],
            format!("https://cdn.example/{}", "x".repeat(48 * 1024)),
            0,
            4,
        )],
    );
    let parsed_no_inline =
        parse_manifest_bytes_with_limits(&no_inline, &ReadLimits::default(), None).unwrap();
    assert!(
        parsed_no_inline.retained_bytes < parsed_tiny.retained_bytes - 32 * 1024,
        "non-inline manifest should not retain decoded buffer: no_inline={} tiny={}",
        parsed_no_inline.retained_bytes,
        parsed_tiny.retained_bytes
    );

    // An empty inline chunk (`Bytes::new()`) does not retain the decoded FlatBuffer either.
    let empty_inline = build_test_manifest(
        [33u8; 12],
        node_id,
        &[
            TestChunk::Inline(vec![0], Vec::new()),
            TestChunk::Virtual(
                vec![1],
                format!("https://cdn.example/{}", "x".repeat(48 * 1024)),
                0,
                4,
            ),
        ],
    );
    let parsed_empty_inline =
        parse_manifest_bytes_with_limits(&empty_inline, &ReadLimits::default(), None).unwrap();
    assert!(
        parsed_empty_inline.retained_bytes < parsed_tiny.retained_bytes - 32 * 1024,
        "empty inline chunk must not charge decoded buffer: empty_inline={} tiny={}",
        parsed_empty_inline.retained_bytes,
        parsed_tiny.retained_bytes
    );
}

#[test]
fn manifest_cache_byte_budget_eviction_and_accounting() {
    let snap_id = [40u8; 12];
    let node_id = [4u8; 8];
    let m0 = [41u8; 12];
    let m1 = [42u8; 12];
    let m2 = [43u8; 12];
    let m_big = [44u8; 12];

    let mk_man = |id: [u8; 12], coord: u32, payload_len: usize| {
        build_test_manifest(
            id,
            node_id,
            &[TestChunk::Inline(
                vec![coord],
                vec![coord as u8; payload_len],
            )],
        )
    };
    let man0 = mk_man(m0, 0, 8 * 1024);
    let man1 = mk_man(m1, 1, 8 * 1024);
    let man2 = mk_man(m2, 2, 8 * 1024);
    let man_big = mk_man(m_big, 3, 40 * 1024);

    let snap = build_test_snapshot(
        snap_id,
        br#"{"attributes":{}}"#,
        &[TestArraySpec {
            node_id,
            path: "/a".into(),
            zarr_json: minimal_array_json(),
            shape: vec![(4, 4)],
            dim_names: vec!["x".into()],
            manifests: vec![
                (m0, vec![(0, 1)]),
                (m1, vec![(1, 2)]),
                (m2, vec![(2, 3)]),
                (m_big, vec![(3, 4)]),
            ],
        }],
    );

    let mut mem = MemoryStore::new();
    mem.insert(format!("snapshots/{}", encode_crockford(&snap_id)), snap);
    mem.insert(format!("manifests/{}", encode_crockford(&m0)), man0);
    mem.insert(format!("manifests/{}", encode_crockford(&m1)), man1);
    mem.insert(format!("manifests/{}", encode_crockford(&m2)), man2);
    mem.insert(format!("manifests/{}", encode_crockford(&m_big)), man_big);
    let rec = recording(mem);

    // Allow up to 16 entries by count, but only ~22 KiB of cached manifests by bytes
    // (fits 2 of the 8 KiB manifests, evicts oldest on the 3rd, and refuses to cache the 40 KiB one).
    let cache_cap = 22 * 1024;
    let store = open(
        builder(&rec).version(snapshot_ref(&snap_id)).limits(
            ReadLimits::default()
                .with_max_cached_manifests(16)
                .with_max_cached_manifest_bytes(Some(cache_cap)),
        ),
    )
    .unwrap();

    let snap_bytes = store.snapshot_metadata_bytes();
    assert_eq!(store.cached_manifest_count(), 0);
    assert_eq!(store.cached_manifest_bytes(), 0);

    // Load m0 and m1: both fit in the 22 KiB cache.
    assert_eq!(get(&store, "a/c/0").unwrap().unwrap().len(), 8 * 1024);
    assert_eq!(store.cached_manifest_count(), 1);
    let after_m0 = store.cached_manifest_bytes();
    assert!(after_m0 >= 8 * 1024 && after_m0 <= cache_cap);

    assert_eq!(get(&store, "a/c/1").unwrap().unwrap().len(), 8 * 1024);
    assert_eq!(store.cached_manifest_count(), 2);
    assert!(store.cached_manifest_bytes() <= cache_cap);
    assert_eq!(
        store.retained_metadata_bytes(),
        snap_bytes + store.cached_manifest_bytes()
    );

    // Loading m2 evicts m0 (oldest) to stay under cache_cap.
    assert_eq!(get(&store, "a/c/2").unwrap().unwrap().len(), 8 * 1024);
    assert_eq!(store.cached_manifest_count(), 2);
    assert!(store.cached_manifest_bytes() <= cache_cap);

    // Loading m_big (40 KiB > cache_cap) still succeeds without evicting m1/m2!
    assert_eq!(get(&store, "a/c/3").unwrap().unwrap().len(), 40 * 1024);
    assert_eq!(store.cached_manifest_count(), 2);

    // Re-reading m1 hits the cache (no new fetch), while re-reading m0 misses (1 new fetch).
    let m0_key = format!("manifests/{}", encode_crockford(&m0));
    let m1_key = format!("manifests/{}", encode_crockford(&m1));
    let initial_calls = rec.take_calls();
    let count_get = |calls: &[Call], key: &str| {
        calls
            .iter()
            .filter(|c| matches!(c, Call::Get(k, _) if k == key))
            .count()
    };
    assert_eq!(count_get(&initial_calls, &m0_key), 1);
    assert_eq!(count_get(&initial_calls, &m1_key), 1);

    assert_eq!(get(&store, "a/c/1").unwrap().unwrap().len(), 8 * 1024);
    assert_eq!(
        count_get(&rec.take_calls(), &m1_key),
        0,
        "m1 must still be cached"
    );

    assert_eq!(get(&store, "a/c/0").unwrap().unwrap().len(), 8 * 1024);
    assert_eq!(
        count_get(&rec.take_calls(), &m0_key),
        1,
        "m0 must have been evicted by byte cap"
    );

    // clear_manifest_cache drops all cached entries and resets accounting.
    store.clear_manifest_cache();
    assert_eq!(store.cached_manifest_count(), 0);
    assert_eq!(store.cached_manifest_bytes(), 0);
    assert_eq!(store.retained_metadata_bytes(), snap_bytes);

    // Combined max_parsed_metadata_bytes bounds snapshot + cached manifests + live manifest:
    // loading m0, m1, m2 in sequence evicts older manifests as needed and never exceeds total_cap,
    // while m_big alone exceeds remaining budget and fails with LimitExceeded.
    let total_cap = snap_bytes + 14 * 1024;
    let bounded_store = open(
        builder(&rec).version(snapshot_ref(&snap_id)).limits(
            ReadLimits::default()
                .with_max_cached_manifests(16)
                .with_max_parsed_metadata_bytes(Some(total_cap)),
        ),
    )
    .unwrap();
    assert!(get(&bounded_store, "a/c/0").unwrap().is_some());
    assert!(bounded_store.retained_metadata_bytes() <= total_cap);
    assert_eq!(bounded_store.cached_manifest_count(), 1);
    // Loading m1 must evict m0 to stay within total_cap.
    assert!(get(&bounded_store, "a/c/1").unwrap().is_some());
    assert!(bounded_store.retained_metadata_bytes() <= total_cap);
    assert_eq!(bounded_store.cached_manifest_count(), 1);
    let err = get(&bounded_store, "a/c/3").unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");
    assert!(bounded_store.retained_metadata_bytes() <= total_cap);
}

#[test]
fn fixture_v2_repo_manifests_containers_and_checksums_round_trip() {
    let snap_main = [50u8; 12];
    let snap_tag = [51u8; 12];
    let man_id = [52u8; 12];
    let node_id = [5u8; 8];

    let repo = build_icechunk_repo_v2_with(&IcechunkRepoV2Spec {
        snaps: &[snap_main, snap_tag],
        branches: &[("main", 0)],
        tags: &[("release-1", 1)],
        virtual_chunk_containers: Some(&["https://allowed.example/data/"]),
    });
    // Verify genuine spec_version == 2 envelope AND spec-conformant inner Repo fields.
    let (repo_ver, repo_fb) = unwrap_icechunk_file(&repo, FILE_TYPE_REPO, 1 << 20).unwrap();
    assert_eq!(repo_ver, 2);
    let repo_root = FbTable::root(&repo_fb).unwrap();
    assert_eq!(
        repo_root.get_u8(0, 0).unwrap(),
        2,
        "inner Repo.spec_version"
    );
    assert!(repo_root.get_table_vec_opt(1).unwrap().is_some(), "tags");
    assert!(
        repo_root.get_table_vec_opt(2).unwrap().is_some(),
        "branches"
    );
    assert!(
        repo_root.get_table_vec_opt(3).unwrap().is_some(),
        "deleted_tags"
    );
    assert!(repo_root.get_table(5).unwrap().is_some(), "status");
    assert!(
        repo_root.get_table_vec_opt(6).unwrap().is_some(),
        "latest_updates"
    );
    let first_snap = repo_root.get_table_vec(4).unwrap().next().unwrap().unwrap();
    assert!(
        first_snap.get_str(3).unwrap().is_some(),
        "SnapshotInfo.message"
    );

    let manifest = build_icechunk_manifest_versioned(
        2,
        man_id,
        &[(
            node_id,
            &[
                TestChunk::VirtualChecked(
                    vec![0],
                    "https://allowed.example/data/a.bin".into(),
                    16,
                    32,
                    IcechunkTestChecksum::Etag("\"etag-v2\"".into()),
                ),
                TestChunk::VirtualChecked(
                    vec![1],
                    "https://allowed.example/data/b.bin".into(),
                    0,
                    64,
                    IcechunkTestChecksum::LastModified(1_700_000_000),
                ),
                TestChunk::Virtual(vec![2], "https://denied.example/other/c.bin".into(), 0, 16),
            ],
        )],
        &IcechunkManifestExtras::default(),
    );
    let (man_ver, _) = unwrap_icechunk_file(&manifest, FILE_TYPE_MANIFEST, 1 << 20).unwrap();
    assert_eq!(man_ver, 2);

    let snap = build_icechunk_snapshot_versioned(
        2,
        snap_tag,
        br#"{"attributes":{}}"#,
        &[TestArraySpec {
            node_id,
            path: "/v".into(),
            zarr_json: minimal_array_json(),
            shape: vec![(3, 3)],
            dim_names: vec!["x".into()],
            manifests: vec![(man_id, vec![(0, 3)])],
        }],
    );
    let (snap_ver, _) = unwrap_icechunk_file(&snap, FILE_TYPE_SNAPSHOT, 1 << 20).unwrap();
    assert_eq!(snap_ver, 2);

    let mut mem = MemoryStore::new();
    mem.insert("repo", repo);
    mem.insert(format!("snapshots/{}", encode_crockford(&snap_tag)), snap);
    mem.insert(format!("manifests/{}", encode_crockford(&man_id)), manifest);
    let rec = recording(mem);

    let store = open(
        builder(&rec)
            .version(IcechunkRef::tag("release-1").unwrap())
            .endpoints(prefixes(&[
                "https://allowed.example/",
                "https://denied.example/",
            ])),
    )
    .unwrap();
    assert_eq!(store.snapshot_id().as_str(), encode_crockford(&snap_tag));

    // Both checksum forms survive resolution as ValidatedExternal.
    match resolve_key(&store, "v/c/0").unwrap().unwrap() {
        ChunkLocation::ValidatedExternal {
            uri,
            range,
            validator,
        } => {
            assert_eq!(&*uri, "https://allowed.example/data/a.bin");
            assert_eq!(range, Some(br(16, 32)));
            assert_eq!(validator, ChunkValidator::Etag(Arc::from("\"etag-v2\"")));
        }
        other => panic!("expected ValidatedExternal Etag, got {other:?}"),
    }
    match resolve_key(&store, "v/c/1").unwrap().unwrap() {
        ChunkLocation::ValidatedExternal {
            uri,
            range,
            validator,
        } => {
            assert_eq!(&*uri, "https://allowed.example/data/b.bin");
            assert_eq!(range, Some(br(0, 64)));
            assert_eq!(validator, ChunkValidator::LastModified(1_700_000_000));
        }
        other => panic!("expected ValidatedExternal LastModified, got {other:?}"),
    }
    // Embedded v2 virtual_chunk_containers allowlist refuses targets outside the container.
    let err = resolve_key(&store, "v/c/2").unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Forbidden, "{err:?}");
}
