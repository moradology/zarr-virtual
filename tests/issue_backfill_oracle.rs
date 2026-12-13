//! Backfilled `#[ignore]` oracle tests proving open issues #41–#45 and #53–#55 in `zarr-virtual`.
//! (Issues #46 and #47 are already closed/fixed on `origin/main`.)
//!
//! Each test asserts the **correct** post-fix behavior and MUST FAIL on current code when run
//! with `cargo test --all-features --test issue_backfill_oracle -- --ignored`.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use futures_executor::block_on;
use serde_json::json;
use zarr_virtual::{
    ArrayMeta, EndpointPolicy, ErrorKind, MemoryStore, Origin, ReadLimits, ZarrHierarchy,
};

#[test]
#[ignore = "tracks #41: EndpointPolicy (LocalTargets::Under) accepts file://<remote-host>/<path> URIs"]
fn issue_41_endpoint_policy_rejects_remote_host_file_uri() {
    let policy = EndpointPolicy::allow_local_under(["/data"]);
    let err = policy
        .authorize(Origin::Local, "file://attacker.example/data/secret.nc")
        .expect_err("file://<remote-host>/<path> must be rejected as Forbidden");
    assert_eq!(err.kind(), ErrorKind::Forbidden);
}

#[test]
#[ignore = "tracks #43: Zarr v3 extension data_type configurations are silently discarded"]
fn issue_43_v3_extension_data_type_configuration_preserved() {
    let make = |width: u32| {
        json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4],
            "data_type": { "name": "custom_dtype", "configuration": { "width": width } },
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": 0,
            "codecs": [{ "name": "bytes" }]
        })
    };
    let meta4 = ArrayMeta::from_v3_value(&make(4)).expect("parse width=4 extension dtype");
    let meta8 = ArrayMeta::from_v3_value(&make(8)).expect("parse width=8 extension dtype");
    assert_ne!(
        meta4, meta8,
        "distinct extension data_type configurations must produce distinct ArrayMeta values"
    );
}

#[test]
#[ignore = "tracks #44: ReadLimits bypassed on consolidated/root opens, walk_group lacks dedup/cycle guard, and v2/v3 node validation is inconsistent"]
fn issue_44_consolidated_v2_enforces_max_hierarchy_nodes() {
    let v2_arr = json!({
        "zarr_format": 2,
        "shape": [4],
        "chunks": [2],
        "dtype": "<f4",
        "compressor": null,
        "fill_value": 0.0,
        "order": "C",
        "filters": null
    });
    let zmetadata = json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            "a/.zarray": v2_arr,
            "b/.zarray": v2_arr,
            "c/.zarray": v2_arr
        }
    });
    let mut store = MemoryStore::new();
    store.insert(".zmetadata", serde_json::to_vec(&zmetadata).unwrap());

    let limits = ReadLimits::default().with_max_hierarchy_nodes(1);
    let err = block_on(ZarrHierarchy::open(&store, &limits))
        .expect_err("consolidated v2 open with 4 nodes must fail when max_hierarchy_nodes=1");
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
}

#[cfg(feature = "kerchunk")]
#[test]
#[ignore = "tracks #45: KerchunkStore and IcechunkStore list_dir omit chunk objects/directories, violating Store::list_dir contract"]
fn issue_45_kerchunk_list_dir_does_not_omit_readable_chunks() {
    use zarr_virtual::{GetOptions, KerchunkStore, Store};

    let refs = json!({
        "version": 1,
        "refs": {
            ".zgroup": "{\"zarr_format\":2}",
            "g/.zgroup": "{\"zarr_format\":2}",
            "g/v/.zarray": "{\"zarr_format\":2,\"shape\":[4],\"chunks\":[4],\"dtype\":\"<u1\",\"compressor\":null,\"fill_value\":0,\"order\":\"C\",\"filters\":null}",
            "g/v/0": "AAAA"
        }
    });
    let store = KerchunkStore::builder(MemoryStore::new())
        .parse(&serde_json::to_vec(&refs).unwrap())
        .expect("open KerchunkStore");

    let chunk = block_on(store.get("g/v/0", GetOptions::default()))
        .expect("get chunk")
        .expect("chunk must exist");
    assert!(!chunk.bytes.is_empty());

    if let Some(listing) = block_on(store.list_dir("g/v")).expect("list_dir") {
        assert!(
            listing.iter().any(|f| f == "0"),
            "Store::list_dir(\"g/v\") returned Some(...) but omitted readable chunk \"0\": {listing:?}"
        );
    }
}

#[cfg(all(feature = "icechunk", feature = "__fixtures"))]
mod icechunk_issues {
    use std::collections::HashMap;
    use std::future::{self, Future};

    use bytes::Bytes;
    use futures_executor::block_on;
    use zarr_virtual::fixture::{
        FbBuilder, FbField, IcechunkArraySpec, MANIFEST_FILE_TYPE, build_icechunk_repo_v2,
        build_icechunk_snapshot, encode_crockford, wrap_icechunk_binary,
    };
    use zarr_virtual::{
        ArrayMeta, AuthorizedUri, EndpointPolicy, Error, ErrorKind, GetOptions, GetResult,
        IcechunkRef, IcechunkStore, LocalTargets, MaybeSend, MemoryStore, Origin, Store,
        UndeclaredContainers,
    };

    #[test]
    #[ignore = "tracks #42: synthesize_array_meta fabricates ambiguous chunk shapes from chunk counts, fails on 0-D scalar arrays, and loses unnamed dimensions"]
    fn issue_42_icechunk_synthesize_array_meta_0d_scalar_array() {
        let snap_id = [1u8; 12];
        let snap_b32 = encode_crockford(&snap_id);
        let user_data = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "data_type": "float32",
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0.0,
            "codecs": [{"name": "bytes"}]
        }"#;
        let snap = build_icechunk_snapshot(
            snap_id,
            br#"{"zarr_format":3,"node_type":"group"}"#,
            &[IcechunkArraySpec {
                node_id: [2u8; 8],
                path: "/scalar".into(),
                zarr_json: user_data.to_vec(),
                shape: vec![],
                dim_names: vec![],
                manifests: vec![],
            }],
        );
        let mut backing = MemoryStore::new();
        backing.insert(
            "refs/branch.main/ref.json",
            format!(r#"{{"snapshot":"{snap_b32}"}}"#).into_bytes(),
        );
        backing.insert(format!("snapshots/{snap_b32}"), snap);

        let store = block_on(
            IcechunkStore::builder(backing)
                .version(IcechunkRef::main())
                .endpoints(EndpointPolicy::default())
                .open(),
        )
        .expect("open IcechunkStore");
        let zarr_json = block_on(store.get("scalar/zarr.json", GetOptions::default()))
            .expect("get scalar/zarr.json")
            .expect("scalar/zarr.json must exist");
        let meta = ArrayMeta::from_v3(&zarr_json.bytes)
            .expect("0-D scalar array must synthesize shape: [] and chunk_grid");
        assert_eq!(meta.rank(), 0);
    }

    #[test]
    #[ignore = "tracks #53: legacy v1 refs and config.yaml override authoritative Icechunk v2 repo metadata, and missing v2 branches can return Unsupported"]
    fn issue_53_v2_repo_overrides_legacy_v1_branch_ref() {
        let snap_v1_id = [0x11u8; 12];
        let snap_v2_id = [0x22u8; 12];
        let snap_v1_b32 = encode_crockford(&snap_v1_id);
        let snap_v2_b32 = encode_crockford(&snap_v2_id);

        let arr_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4],
            "data_type": "uint8",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0,
            "codecs": [{"name": "bytes"}]
        }"#;
        let snap_v1 = build_icechunk_snapshot(
            snap_v1_id,
            br#"{"zarr_format":3,"node_type":"group"}"#,
            &[IcechunkArraySpec {
                node_id: [1u8; 8],
                path: "/from_v1".into(),
                zarr_json: arr_json.to_vec(),
                shape: vec![(4, 1)],
                dim_names: vec!["x".into()],
                manifests: vec![],
            }],
        );
        let snap_v2 = build_icechunk_snapshot(
            snap_v2_id,
            br#"{"zarr_format":3,"node_type":"group"}"#,
            &[IcechunkArraySpec {
                node_id: [2u8; 8],
                path: "/from_v2".into(),
                zarr_json: arr_json.to_vec(),
                shape: vec![(4, 1)],
                dim_names: vec!["x".into()],
                manifests: vec![],
            }],
        );
        let repo = build_icechunk_repo_v2(&[snap_v2_id], &[("main", 0)]);

        let mut backing = MemoryStore::new();
        backing.insert("repo", repo);
        // Retained legacy v1 ref pointing to stale snapshot:
        backing.insert(
            "refs/branch.main/ref.json",
            format!(r#"{{"snapshot":"{snap_v1_b32}"}}"#).into_bytes(),
        );
        backing.insert(format!("snapshots/{snap_v1_b32}"), snap_v1);
        backing.insert(format!("snapshots/{snap_v2_b32}"), snap_v2);

        let store = block_on(
            IcechunkStore::builder(backing)
                .version(IcechunkRef::main())
                .endpoints(EndpointPolicy::default())
                .open(),
        )
        .expect("open mixed v1+v2 repo");
        let v2_arr = block_on(store.get("from_v2/zarr.json", GetOptions::default()))
            .expect("get from_v2/zarr.json");
        assert!(
            v2_arr.is_some(),
            "authoritative v2 repo must take precedence over legacy v1 refs/branch.main/ref.json"
        );
    }

    #[derive(Debug, Default)]
    struct EtagCheckingStore {
        objects: HashMap<String, Bytes>,
        current_etag: &'static str,
    }

    impl Store for EtagCheckingStore {
        fn origin(&self) -> Origin {
            Origin::Local
        }

        fn get<'a>(
            &'a self,
            key: &'a str,
            _opts: GetOptions<'a>,
        ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
            let res = self.objects.get(key).cloned().map(GetResult::new);
            future::ready(Ok(res))
        }

        fn get_external<'a>(
            &'a self,
            _uri: &'a AuthorizedUri,
            opts: GetOptions<'a>,
        ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
            if let Some(expected) = opts.if_match
                && expected != self.current_etag
            {
                return future::ready(Err(Error::new(ErrorKind::SourceChanged, "etag mismatch")));
            }
            future::ready(Ok(Some(GetResult::new(Bytes::from_static(b"STAL")))))
        }
    }

    #[test]
    #[ignore = "tracks #54: virtual chunk checksums (checksum_etag / checksum_last_modified, slots 6-7) are silently discarded"]
    fn issue_54_virtual_chunk_etag_checksum_enforced() {
        let snap_id = [0x33u8; 12];
        let man_id = [0x44u8; 12];
        let node_id = [0x55u8; 8];
        let snap_b32 = encode_crockford(&snap_id);
        let man_b32 = encode_crockford(&man_id);

        // Build manifest with virtual ChunkRef carrying checksum_etag in slot 6.
        let mut fb = FbBuilder::new();
        let ip = fb.push_u32_vec(&[0]);
        let loc = fb.push_str("https://data.example.com/a.bin");
        let etag = fb.push_str("\"etag-v1\"");
        let cref = fb.push_table(
            7,
            &[
                (0, FbField::Offset(ip)),
                (2, FbField::U64(0)),
                (3, FbField::U64(4)),
                (5, FbField::Offset(loc)),
                (6, FbField::Offset(etag)),
            ],
        );
        let crefs_vec = fb.push_offset_vec(&[cref]);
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
        let manifest = wrap_icechunk_binary(MANIFEST_FILE_TYPE, false, &fb.finish(root));

        let arr_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4],
            "data_type": "uint8",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0,
            "codecs": [{"name": "bytes"}]
        }"#;
        let snap = build_icechunk_snapshot(
            snap_id,
            br#"{"zarr_format":3,"node_type":"group"}"#,
            &[IcechunkArraySpec {
                node_id,
                path: "/arr".into(),
                zarr_json: arr_json.to_vec(),
                shape: vec![(4, 1)],
                dim_names: vec!["x".into()],
                manifests: vec![(man_id, vec![(0, 1)])],
            }],
        );

        let mut backing = EtagCheckingStore {
            objects: HashMap::new(),
            current_etag: "\"etag-v2\"",
        };
        backing.objects.insert(
            "refs/branch.main/ref.json".into(),
            Bytes::from(format!(r#"{{"snapshot":"{snap_b32}"}}"#)),
        );
        backing
            .objects
            .insert(format!("snapshots/{snap_b32}"), Bytes::from(snap));
        backing
            .objects
            .insert(format!("manifests/{man_b32}"), Bytes::from(manifest));

        let policy = EndpointPolicy::allow_prefixes(["https://data.example.com/"])
            .unwrap()
            .local_targets(LocalTargets::AnyPath);
        let store = block_on(
            IcechunkStore::builder(backing)
                .version(IcechunkRef::main())
                .undeclared_containers(UndeclaredContainers::EndpointPolicyOnly)
                .endpoints(policy)
                .open(),
        )
        .expect("open IcechunkStore");
        let err = block_on(store.get("arr/c/0", GetOptions::default()))
            .expect_err("stale virtual chunk whose etag changed must fail with SourceChanged");
        assert_eq!(err.kind(), ErrorKind::SourceChanged);
    }

    #[test]
    #[ignore = "tracks #55: malformed ChunkRef payloads silently become holes, and required FlatBuffers fields are treated as optional"]
    fn issue_55_empty_chunk_ref_payload_rejected_as_invalid_metadata() {
        let snap_id = [0x66u8; 12];
        let man_id = [0x77u8; 12];
        let node_id = [0x88u8; 8];
        let snap_b32 = encode_crockford(&snap_id);
        let man_b32 = encode_crockford(&man_id);

        // ChunkRef with index=[0] and NO payload (inline/native/virtual/compressed all absent).
        let mut fb = FbBuilder::new();
        let ip = fb.push_u32_vec(&[0]);
        let cref = fb.push_table(6, &[(0, FbField::Offset(ip))]);
        let crefs_vec = fb.push_offset_vec(&[cref]);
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
        let manifest = wrap_icechunk_binary(MANIFEST_FILE_TYPE, false, &fb.finish(root));

        let arr_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4],
            "data_type": "uint8",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0,
            "codecs": [{"name": "bytes"}]
        }"#;
        let snap = build_icechunk_snapshot(
            snap_id,
            br#"{"zarr_format":3,"node_type":"group"}"#,
            &[IcechunkArraySpec {
                node_id,
                path: "/arr".into(),
                zarr_json: arr_json.to_vec(),
                shape: vec![(4, 1)],
                dim_names: vec!["x".into()],
                manifests: vec![(man_id, vec![(0, 1)])],
            }],
        );

        let mut backing = MemoryStore::new();
        backing.insert(
            "refs/branch.main/ref.json",
            format!(r#"{{"snapshot":"{snap_b32}"}}"#).into_bytes(),
        );
        backing.insert(format!("snapshots/{snap_b32}"), snap);
        backing.insert(format!("manifests/{man_b32}"), manifest);

        let store = block_on(
            IcechunkStore::builder(backing)
                .version(IcechunkRef::main())
                .endpoints(EndpointPolicy::default())
                .open(),
        )
        .expect("open IcechunkStore");
        let err = block_on(store.get("arr/c/0", GetOptions::default())).expect_err(
            "ChunkRef with no payload must fail with InvalidMetadata, not silently become a hole",
        );
        assert_eq!(err.kind(), ErrorKind::InvalidMetadata);
    }
}
