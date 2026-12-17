//! Check both discovery routes in each format against one generated tree.
#![no_main]

use std::collections::BTreeMap;

use futures_executor::block_on;
use libfuzzer_sys::fuzz_target;
use serde_json::{Value, json};
use zarr_virtual::{ArrayMeta, Discovery, MemoryStore, ReadLimits, ZarrHierarchy, ZarrVersion};

struct Array {
    shape: Vec<u64>,
    chunks: Vec<u64>,
    dtype: (&'static str, &'static str),
    fill: u8,
    slash: bool,
}

struct Node {
    attrs: Value,
    array: Option<Array>,
}

type Tree = BTreeMap<String, Node>;

fn tree(data: &[u8]) -> Tree {
    let mut nodes = Tree::new();
    let mut groups = vec![String::new()];
    nodes.insert(
        String::new(),
        Node {
            attrs: json!({"size": data.len().min(72)}),
            array: None,
        },
    );

    // Each record selects an existing group. Unique names prevent collisions and
    // the last record always supplies an array, even for a one-byte input.
    let mut records = data.chunks(6).take(12).peekable();
    while let Some(record) = records.next() {
        let mut bytes = [0; 6];
        bytes[..record.len()].copy_from_slice(record);
        let [parent, flags, fill, x, y, z] = bytes;
        let prefix = &groups[usize::from(parent >> 1) % groups.len()];
        let path = format!("{prefix}n{}", nodes.len());
        let array = if parent & 1 != 0 && records.peek().is_some() {
            groups.push(format!("{path}/"));
            None
        } else {
            let axes = [x, y, z];
            let dims = &axes[..usize::from(flags & 3)];
            Some(Array {
                shape: dims.iter().map(|&n| u64::from(n & 31)).collect(),
                chunks: dims.iter().map(|&n| 1 + u64::from(n >> 5)).collect(),
                dtype: [
                    ("|u1", "uint8"),
                    ("<i2", "int16"),
                    ("<f4", "float32"),
                    ("<f8", "float64"),
                ][usize::from(flags >> 3 & 3)],
                fill,
                slash: flags & 4 != 0,
            })
        };
        let attrs = if flags & 32 == 0 {
            json!({})
        } else {
            json!({"label": path, "values":[fill, {"flag": flags & 64 != 0}]})
        };
        nodes.insert(path, Node { attrs, array });
    }
    nodes
}

fn bytes(value: &Value) -> Vec<u8> {
    serde_json::to_vec(value).unwrap()
}

fn check(tree: &Tree, version: ZarrVersion) {
    let v3 = version == ZarrVersion::V3;
    let mut individual = MemoryStore::new();
    let mut consolidated = MemoryStore::new();
    let mut entries = json!({});
    let mut root = Value::Null;
    let mut arrays = BTreeMap::new();
    for (path, node) in tree {
        let prefix = if path.is_empty() {
            String::new()
        } else {
            format!("{path}/")
        };
        let attrs = &node.attrs;
        let doc = match (&node.array, v3) {
            (None, false) => json!({"zarr_format":2}),
            (None, true) => json!({"zarr_format":3,"node_type":"group","attributes":attrs}),
            (Some(a), false) => json!({
                "zarr_format":2,"shape":a.shape,"chunks":a.chunks,"dtype":a.dtype.0,
                "order":"C","filters":null,"compressor":null,"fill_value":a.fill,
                "dimension_separator":if a.slash {"/"} else {"."}
            }),
            (Some(a), true) => json!({
                "zarr_format":3,"node_type":"array","attributes":attrs,
                "shape":a.shape,"data_type":a.dtype.1,"fill_value":a.fill,
                "chunk_grid":{"name":"regular","configuration":{"chunk_shape":a.chunks}},
                "chunk_key_encoding":{"name":if a.slash {"default"} else {"v2"},
                    "configuration":{"separator":if a.slash {"/"} else {"."}}},
                "codecs":[{"name":"bytes","configuration":{"endian":"little"}}]
            }),
        };
        if node.array.is_some() {
            let parsed = if v3 {
                ArrayMeta::from_v3(&bytes(&doc))
            } else {
                ArrayMeta::from_v2(&bytes(&doc), Some(&bytes(attrs)))
            };
            arrays.insert(path.as_str(), parsed.unwrap());
        }
        if v3 {
            individual.insert(format!("{prefix}zarr.json"), bytes(&doc));
            if path.is_empty() {
                root = doc;
            } else {
                entries[path] = doc;
            }
        } else {
            let name = if node.array.is_some() {
                ".zarray"
            } else {
                ".zgroup"
            };
            entries[format!("{prefix}{name}")] = doc;
            entries[format!("{prefix}.zattrs")] = attrs.clone();
        }
    }
    // No descendant files in the consolidated store, so a fallback walk cannot mask errors.
    if v3 {
        root["consolidated_metadata"] =
            json!({"kind":"inline","must_understand":false,"metadata":entries});
        consolidated.insert("zarr.json", bytes(&root));
    } else {
        for (key, value) in entries.as_object().unwrap() {
            individual.insert(key, bytes(value));
        }
        consolidated.insert(
            ".zmetadata",
            bytes(&json!({"zarr_consolidated_format":1,"metadata":entries})),
        );
    }

    for (store, discovery) in [
        (individual, Discovery::Listed),
        (consolidated, Discovery::Consolidated),
    ] {
        let h = block_on(ZarrHierarchy::open(&store, &ReadLimits::default())).unwrap();
        assert_eq!(h.version(), version);
        assert_eq!(h.discovery(), discovery);
        assert!(h.nodes().keys().eq(tree.keys()));
        assert!(h.array_paths().eq(arrays.keys().copied()));
        for (path, node) in tree {
            let Some(a) = &node.array else {
                assert_eq!(json!(h.group(path).unwrap().attributes), node.attrs);
                continue;
            };
            let array = h.array(path).unwrap();
            let meta = array.meta();
            assert_eq!(meta, &arrays[path.as_str()]);
            assert_eq!(meta.shape, a.shape);
            assert_eq!(meta.chunk_shape, a.chunks);
            assert_eq!(meta.data_type, if v3 { a.dtype.1 } else { a.dtype.0 });
            assert_eq!(meta.fill_value, Some(json!(a.fill)));
            assert_eq!(json!(meta.attributes), node.attrs);
            // Probe the far corner. Empty grids still have a defined encoding,
            // but no coordinate is valid for the hierarchy's checked lookup.
            let index: Vec<_> = a
                .shape
                .iter()
                .zip(&a.chunks)
                .map(|(&n, &c)| n.saturating_sub(1) / c)
                .collect();
            let parts: Vec<_> = index.iter().map(u64::to_string).collect();
            let expected = match (v3 && a.slash, parts.is_empty()) {
                (true, true) => "c".into(),
                (true, false) => format!("c/{}", parts.join("/")),
                (false, true) => "0".into(),
                (false, false) => parts.join(if a.slash { "/" } else { "." }),
            };
            assert_eq!(meta.chunk_key.key(&index), expected);
            let coords: Vec<_> = index.iter().map(|&i| i as usize).collect();
            if a.shape.contains(&0) {
                assert!(array.chunk_key(&coords).is_err());
            } else {
                assert_eq!(
                    array.chunk_key(&coords).unwrap(),
                    format!("{path}/{expected}")
                );
                assert_eq!(
                    h.chunk_key(path, &coords).unwrap(),
                    format!("{path}/{expected}")
                );
            }
        }
    }
}

fuzz_target!(|data: &[u8]| {
    let nodes = tree(data);
    check(&nodes, ZarrVersion::V2);
    check(&nodes, ZarrVersion::V3);
});
