//! Deterministic Zarr v2/v3 `ZarrHierarchy` metadata validation oracle.
//!
//! Reference: Zarr v3 Core specification (group/array `zarr.json` JSON object, integer
//! `zarr_format == 3`, string `node_type`, object-or-null `attributes`) and Zarr v2 specification
//! (`.zgroup` JSON object with `zarr_format == 2`, `.zattrs` JSON object, `.zmetadata` with
//! `zarr_consolidated_format == 1`, no path simultaneously group and array), cross-checked
//! against `zarr-python 3.4.2`.
//!
//! Seed: `202612130332` (SplitMix64).
//!
//! Replay:
//! ```text
//! cargo test --test hierarchy_validation_oracle
//! cargo test --no-default-features --test hierarchy_validation_oracle
//! ```
#![allow(clippy::unwrap_used, clippy::expect_used)]

use futures_executor::block_on;
use serde_json::{Value, json};
#[cfg(feature = "kerchunk")]
use zarr_virtual::KerchunkStore;
use zarr_virtual::{Discovery, ErrorKind, MemoryStore, ReadLimits, ZarrHierarchy, ZarrVersion};

const SEED: u64 = 202612130332;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + (self.next() % (hi - lo + 1))
    }
}

fn open(store: &MemoryStore) -> Result<ZarrHierarchy, zarr_virtual::Error> {
    block_on(ZarrHierarchy::open(store, &ReadLimits::default()))
}

fn valid_v2_array() -> Value {
    json!({
        "zarr_format": 2,
        "shape": [4],
        "chunks": [2],
        "dtype": "<f4",
        "compressor": null,
        "fill_value": 0.0,
        "order": "C",
        "filters": null
    })
}

fn valid_v3_array() -> Value {
    json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4],
        "data_type": "float32",
        "chunk_grid": {
            "name": "regular",
            "configuration": { "chunk_shape": [2] }
        },
        "chunk_key_encoding": {
            "name": "default",
            "configuration": { "separator": "/" }
        },
        "fill_value": 0.0,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
    })
}

#[test]
fn seeded_valid_v2_and_v3_hierarchies_agree_across_walked_and_consolidated() {
    let mut rng = SplitMix64(SEED);
    let mut checked = 0usize;

    for case in 0..32 {
        let depth = rng.range(1, 3) as usize;
        let path: String = (0..depth)
            .map(|d| format!("g{case}_{d}"))
            .collect::<Vec<_>>()
            .join("/");
        let arr_path = format!("{path}/arr");
        let attr_val = rng.range(0, 10_000);

        // 1. Zarr v2 walked vs consolidated (.zmetadata)
        let mut v2_walk = MemoryStore::new();
        let mut v2_meta_map = serde_json::Map::new();
        v2_walk.insert(".zgroup", br#"{"zarr_format":2}"#.to_vec());
        v2_walk.insert(".zattrs", format!(r#"{{"seed":{attr_val}}}"#).into_bytes());
        v2_meta_map.insert(".zgroup".into(), json!({"zarr_format": 2}));
        v2_meta_map.insert(".zattrs".into(), json!({"seed": attr_val}));

        let mut cur = String::new();
        for seg in path.split('/') {
            if !cur.is_empty() {
                cur.push('/');
            }
            cur.push_str(seg);
            v2_walk.insert(format!("{cur}/.zgroup"), br#"{"zarr_format":2}"#.to_vec());
            v2_meta_map.insert(format!("{cur}/.zgroup"), json!({"zarr_format": 2}));
        }
        v2_walk.insert(
            format!("{arr_path}/.zarray"),
            serde_json::to_vec(&valid_v2_array()).unwrap(),
        );
        v2_meta_map.insert(format!("{arr_path}/.zarray"), valid_v2_array());

        let mut v2_cons = MemoryStore::new();
        v2_cons.insert(
            ".zmetadata",
            serde_json::to_vec(&json!({
                "zarr_consolidated_format": 1,
                "metadata": Value::Object(v2_meta_map)
            }))
            .unwrap(),
        );

        let h_walk = open(&v2_walk).unwrap();
        let h_cons = open(&v2_cons).unwrap();
        assert_eq!(h_walk.version(), ZarrVersion::V2);
        assert_eq!(h_cons.version(), ZarrVersion::V2);
        assert_eq!(h_walk.discovery(), Discovery::Listed);
        assert_eq!(h_cons.discovery(), Discovery::Consolidated);
        assert_eq!(h_walk.nodes(), h_cons.nodes());
        checked += 2;

        // 2. Zarr v3 walked vs consolidated (including attributes: null on alternating cases)
        let root_attrs = if case % 2 == 0 {
            json!({"seed": attr_val})
        } else {
            Value::Null
        };
        let mut v3_walk = MemoryStore::new();
        let mut v3_cons_map = serde_json::Map::new();
        v3_walk.insert(
            "zarr.json",
            serde_json::to_vec(&json!({
                "zarr_format": 3,
                "node_type": "group",
                "attributes": root_attrs
            }))
            .unwrap(),
        );
        let mut cur = String::new();
        for seg in path.split('/') {
            if !cur.is_empty() {
                cur.push('/');
            }
            cur.push_str(seg);
            let grp = json!({"zarr_format": 3, "node_type": "group", "attributes": {}});
            v3_walk.insert(
                format!("{cur}/zarr.json"),
                serde_json::to_vec(&grp).unwrap(),
            );
            v3_cons_map.insert(cur.clone(), grp);
        }
        v3_walk.insert(
            format!("{arr_path}/zarr.json"),
            serde_json::to_vec(&valid_v3_array()).unwrap(),
        );
        v3_cons_map.insert(arr_path.clone(), valid_v3_array());

        let mut v3_cons = MemoryStore::new();
        v3_cons.insert(
            "zarr.json",
            serde_json::to_vec(&json!({
                "zarr_format": 3,
                "node_type": "group",
                "attributes": root_attrs,
                "consolidated_metadata": {
                    "kind": "inline",
                    "metadata": Value::Object(v3_cons_map)
                }
            }))
            .unwrap(),
        );

        let h3_walk = open(&v3_walk).unwrap();
        let h3_cons = open(&v3_cons).unwrap();
        assert_eq!(h3_walk.version(), ZarrVersion::V3);
        assert_eq!(h3_cons.version(), ZarrVersion::V3);
        assert_eq!(h3_walk.discovery(), Discovery::Listed);
        assert_eq!(h3_cons.discovery(), Discovery::Consolidated);
        assert_eq!(h3_walk.nodes(), h3_cons.nodes());
        checked += 2;
    }

    assert_eq!(checked, 128);
}

#[test]
fn invalid_hierarchy_metadata_is_rejected_across_all_open_paths() {
    let mut failures: Vec<String> = Vec::new();
    let mut total = 0usize;

    let mut check_err =
        |label: String, res: Result<ZarrHierarchy, zarr_virtual::Error>, want: ErrorKind| {
            total += 1;
            match res {
                Err(e) if e.kind() == want => {}
                other => failures.push(format!("{label}: expected {want:?}, got {other:?}")),
            }
        };

    let non_objects = [
        json!([]),
        json!(42),
        json!("oops"),
        json!(true),
        Value::Null,
    ];
    let bad_format_types = [
        json!("2"),
        json!("3"),
        json!(2.5),
        json!(-1),
        json!(true),
        Value::Null,
        json!([]),
        json!({}),
    ];
    let bad_v2_versions = [0u64, 1, 3, 99];
    let bad_v3_versions = [0u64, 1, 2, 4, 99];
    let bad_node_types = [
        json!(123),
        json!(true),
        Value::Null,
        json!([]),
        json!({}),
        json!("dataset"),
        json!(""),
    ];

    // 1. Zarr v2 walked: non-object .zgroup, bad zarr_format, non-object .zattrs
    for (i, v) in non_objects.iter().enumerate() {
        let mut s = MemoryStore::new();
        s.insert(".zgroup", serde_json::to_vec(v).unwrap());
        check_err(
            format!("v2_walk_root_nonobj_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );

        let mut s = MemoryStore::new();
        s.insert(".zgroup", br#"{"zarr_format":2}"#.to_vec());
        s.insert("sub/.zgroup", serde_json::to_vec(v).unwrap());
        check_err(
            format!("v2_walk_child_nonobj_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );

        let mut s = MemoryStore::new();
        s.insert(".zgroup", br#"{"zarr_format":2}"#.to_vec());
        s.insert(".zattrs", serde_json::to_vec(v).unwrap());
        check_err(
            format!("v2_walk_root_zattrs_nonobj_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );

        let mut s = MemoryStore::new();
        s.insert(".zgroup", br#"{"zarr_format":2}"#.to_vec());
        s.insert("sub/.zgroup", br#"{"zarr_format":2}"#.to_vec());
        s.insert("sub/.zattrs", serde_json::to_vec(v).unwrap());
        check_err(
            format!("v2_walk_child_zattrs_nonobj_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );
    }
    for (i, v) in bad_format_types.iter().enumerate() {
        let mut s = MemoryStore::new();
        s.insert(
            ".zgroup",
            serde_json::to_vec(&json!({"zarr_format": v})).unwrap(),
        );
        check_err(
            format!("v2_walk_root_fmt_type_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );

        let mut s = MemoryStore::new();
        s.insert(".zgroup", br#"{"zarr_format":2}"#.to_vec());
        s.insert(
            "sub/.zgroup",
            serde_json::to_vec(&json!({"zarr_format": v})).unwrap(),
        );
        check_err(
            format!("v2_walk_child_fmt_type_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );
    }
    for ver in bad_v2_versions {
        let mut s = MemoryStore::new();
        s.insert(
            ".zgroup",
            serde_json::to_vec(&json!({"zarr_format": ver})).unwrap(),
        );
        check_err(
            format!("v2_walk_root_fmt_{ver}"),
            open(&s),
            ErrorKind::Unsupported,
        );
    }

    // 2. Zarr v2 consolidated (.zmetadata): zarr_consolidated_format, .zgroup, .zattrs, conflicts
    {
        let mut s = MemoryStore::new();
        s.insert(
            ".zmetadata",
            serde_json::to_vec(&json!({"metadata": {".zgroup": {"zarr_format": 2}}})).unwrap(),
        );
        check_err(
            "v2_cons_missing_format".into(),
            open(&s),
            ErrorKind::InvalidMetadata,
        );
    }
    for ver in [0u64, 2, 3, 99] {
        let mut s = MemoryStore::new();
        s.insert(
            ".zmetadata",
            serde_json::to_vec(&json!({
                "zarr_consolidated_format": ver,
                "metadata": {".zgroup": {"zarr_format": 2}}
            }))
            .unwrap(),
        );
        check_err(
            format!("v2_cons_unsupported_format_{ver}"),
            open(&s),
            ErrorKind::Unsupported,
        );
    }
    for (i, v) in bad_format_types.iter().enumerate() {
        let mut s = MemoryStore::new();
        s.insert(
            ".zmetadata",
            serde_json::to_vec(&json!({
                "zarr_consolidated_format": v,
                "metadata": {".zgroup": {"zarr_format": 2}}
            }))
            .unwrap(),
        );
        check_err(
            format!("v2_cons_bad_format_type_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );

        let mut s = MemoryStore::new();
        s.insert(
            ".zmetadata",
            serde_json::to_vec(&json!({
                "zarr_consolidated_format": 1,
                "metadata": {".zgroup": {"zarr_format": v}}
            }))
            .unwrap(),
        );
        check_err(
            format!("v2_cons_zgroup_fmt_type_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );
    }
    for (i, v) in non_objects.iter().enumerate() {
        let mut s = MemoryStore::new();
        s.insert(
            ".zmetadata",
            serde_json::to_vec(&json!({
                "zarr_consolidated_format": 1,
                "metadata": {".zgroup": v}
            }))
            .unwrap(),
        );
        check_err(
            format!("v2_cons_zgroup_nonobj_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );

        let mut s = MemoryStore::new();
        s.insert(
            ".zmetadata",
            serde_json::to_vec(&json!({
                "zarr_consolidated_format": 1,
                "metadata": {".zgroup": {"zarr_format": 2}, ".zattrs": v}
            }))
            .unwrap(),
        );
        check_err(
            format!("v2_cons_zattrs_nonobj_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );
    }
    for ver in bad_v2_versions {
        let mut s = MemoryStore::new();
        s.insert(
            ".zmetadata",
            serde_json::to_vec(&json!({
                "zarr_consolidated_format": 1,
                "metadata": {".zgroup": {"zarr_format": ver}}
            }))
            .unwrap(),
        );
        check_err(
            format!("v2_cons_zgroup_fmt_{ver}"),
            open(&s),
            ErrorKind::Unsupported,
        );
    }
    // Conflicting .zgroup and .zarray at same path (root and nested)
    for (label, meta) in [
        (
            "v2_cons_conflict_root",
            json!({".zgroup": {"zarr_format": 2}, ".zarray": valid_v2_array()}),
        ),
        (
            "v2_cons_conflict_nested",
            json!({
                ".zgroup": {"zarr_format": 2},
                "a/.zgroup": {"zarr_format": 2},
                "a/.zarray": valid_v2_array()
            }),
        ),
    ] {
        let mut s = MemoryStore::new();
        s.insert(
            ".zmetadata",
            serde_json::to_vec(&json!({"zarr_consolidated_format": 1, "metadata": meta})).unwrap(),
        );
        check_err(label.into(), open(&s), ErrorKind::InvalidMetadata);
    }

    // 3. Zarr v3 root, consolidated children, and walked children
    for (i, v) in non_objects.iter().enumerate() {
        let mut s = MemoryStore::new();
        s.insert("zarr.json", serde_json::to_vec(v).unwrap());
        check_err(
            format!("v3_root_nonobj_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );

        let mut s = MemoryStore::new();
        s.insert(
            "zarr.json",
            serde_json::to_vec(&json!({
                "zarr_format": 3,
                "node_type": "group",
                "consolidated_metadata": {"kind": "inline", "metadata": {"sub": v}}
            }))
            .unwrap(),
        );
        check_err(
            format!("v3_cons_child_nonobj_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );

        let mut s = MemoryStore::new();
        s.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group"}"#.to_vec(),
        );
        s.insert("sub/zarr.json", serde_json::to_vec(v).unwrap());
        check_err(
            format!("v3_walk_child_nonobj_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );
    }
    for (i, v) in bad_format_types.iter().enumerate() {
        let mut s = MemoryStore::new();
        s.insert(
            "zarr.json",
            serde_json::to_vec(&json!({"zarr_format": v, "node_type": "group"})).unwrap(),
        );
        check_err(
            format!("v3_root_fmt_type_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );

        let mut s = MemoryStore::new();
        s.insert(
            "zarr.json",
            serde_json::to_vec(&json!({
                "zarr_format": 3,
                "node_type": "group",
                "consolidated_metadata": {"kind": "inline", "metadata": {"sub": {"zarr_format": v, "node_type": "group"}}}
            }))
            .unwrap(),
        );
        check_err(
            format!("v3_cons_child_fmt_type_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );

        let mut s = MemoryStore::new();
        s.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group"}"#.to_vec(),
        );
        s.insert(
            "sub/zarr.json",
            serde_json::to_vec(&json!({"zarr_format": v, "node_type": "group"})).unwrap(),
        );
        check_err(
            format!("v3_walk_child_fmt_type_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );
    }
    for ver in bad_v3_versions {
        let mut s = MemoryStore::new();
        s.insert(
            "zarr.json",
            serde_json::to_vec(&json!({"zarr_format": ver, "node_type": "group"})).unwrap(),
        );
        check_err(
            format!("v3_root_fmt_{ver}"),
            open(&s),
            ErrorKind::Unsupported,
        );

        let mut s = MemoryStore::new();
        s.insert(
            "zarr.json",
            serde_json::to_vec(&json!({
                "zarr_format": 3,
                "node_type": "group",
                "consolidated_metadata": {"kind": "inline", "metadata": {"sub": {"zarr_format": ver, "node_type": "group"}}}
            }))
            .unwrap(),
        );
        check_err(
            format!("v3_cons_child_fmt_{ver}"),
            open(&s),
            ErrorKind::Unsupported,
        );

        let mut s = MemoryStore::new();
        s.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group"}"#.to_vec(),
        );
        s.insert(
            "sub/zarr.json",
            serde_json::to_vec(&json!({"zarr_format": ver, "node_type": "group"})).unwrap(),
        );
        check_err(
            format!("v3_walk_child_fmt_{ver}"),
            open(&s),
            ErrorKind::Unsupported,
        );
    }
    for (i, nt) in bad_node_types.iter().enumerate() {
        let mut s = MemoryStore::new();
        s.insert(
            "zarr.json",
            serde_json::to_vec(&json!({"zarr_format": 3, "node_type": nt})).unwrap(),
        );
        check_err(
            format!("v3_root_node_type_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );

        let mut s = MemoryStore::new();
        s.insert(
            "zarr.json",
            serde_json::to_vec(&json!({
                "zarr_format": 3,
                "node_type": "group",
                "consolidated_metadata": {"kind": "inline", "metadata": {"sub": {"zarr_format": 3, "node_type": nt}}}
            }))
            .unwrap(),
        );
        check_err(
            format!("v3_cons_child_node_type_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );

        let mut s = MemoryStore::new();
        s.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group"}"#.to_vec(),
        );
        s.insert(
            "sub/zarr.json",
            serde_json::to_vec(&json!({"zarr_format": 3, "node_type": nt})).unwrap(),
        );
        check_err(
            format!("v3_walk_child_node_type_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );
    }
    // Non-object, non-null attributes in Zarr v3
    for (i, bad_attr) in [json!([]), json!(42), json!("oops"), json!(true)]
        .iter()
        .enumerate()
    {
        let mut s = MemoryStore::new();
        s.insert(
            "zarr.json",
            serde_json::to_vec(
                &json!({"zarr_format": 3, "node_type": "group", "attributes": bad_attr}),
            )
            .unwrap(),
        );
        check_err(
            format!("v3_root_attrs_nonobj_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );

        let mut s = MemoryStore::new();
        s.insert(
            "zarr.json",
            serde_json::to_vec(&json!({
                "zarr_format": 3,
                "node_type": "group",
                "consolidated_metadata": {"kind": "inline", "metadata": {"sub": {"zarr_format": 3, "node_type": "group", "attributes": bad_attr}}}
            }))
            .unwrap(),
        );
        check_err(
            format!("v3_cons_child_attrs_nonobj_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );

        let mut s = MemoryStore::new();
        s.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group"}"#.to_vec(),
        );
        s.insert(
            "sub/zarr.json",
            serde_json::to_vec(
                &json!({"zarr_format": 3, "node_type": "group", "attributes": bad_attr}),
            )
            .unwrap(),
        );
        check_err(
            format!("v3_walk_child_attrs_nonobj_{i}"),
            open(&s),
            ErrorKind::InvalidMetadata,
        );
    }

    // 4. Kerchunk inline v2 path shares from_v2_meta_entries
    #[cfg(feature = "kerchunk")]
    {
        let bad_manifest = serde_json::to_vec(&json!({
            "version": 1,
            "refs": {
                ".zgroup": "{\"zarr_format\":99}"
            }
        }))
        .unwrap();
        let ks = KerchunkStore::builder(MemoryStore::new())
            .parse(&bad_manifest)
            .unwrap();
        check_err(
            "kerchunk_inline_bad_zgroup_fmt".into(),
            block_on(ks.open_hierarchy()),
            ErrorKind::Unsupported,
        );

        let conflict_manifest = serde_json::to_vec(&json!({
            "version": 1,
            "refs": {
                ".zgroup": "{\"zarr_format\":2}",
                "a/.zgroup": "{\"zarr_format\":2}",
                "a/.zarray": serde_json::to_string(&valid_v2_array()).unwrap()
            }
        }))
        .unwrap();
        let ks = KerchunkStore::builder(MemoryStore::new())
            .parse(&conflict_manifest)
            .unwrap();
        check_err(
            "kerchunk_inline_group_array_conflict".into(),
            block_on(ks.open_hierarchy()),
            ErrorKind::InvalidMetadata,
        );
    }

    assert!(
        failures.is_empty(),
        "hierarchy validation oracle failed {}/{total} cases; first 10:\n{}",
        failures.len(),
        failures
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
