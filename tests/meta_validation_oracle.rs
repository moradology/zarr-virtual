//! Deterministic Zarr v2/v3 `ArrayMeta` validation oracle.
//!
//! Reference: Zarr v3 Core specification (Regular Chunk Grid `chunk_shape` positive integers,
//! `dimension_names` rank equality, `chunk_key_encoding` / `node_type` / `zarr_format` typing),
//! Zarr v2 specification (`chunks` positive integers, `dimension_separator` in `{".", "/"}`,
//! `filters` array-or-null, `zarr_format` integer), cross-checked against `zarr-python 3.4.2`
//! (`ArrayV3Metadata.from_dict` / `ArrayV2Metadata.from_dict`).
//!
//! Seed: `202612130152` (SplitMix64).
//!
//! Replay:
//! ```text
//! cargo test --test meta_validation_oracle
//! cargo test --no-default-features --test meta_validation_oracle
//! ```
#![allow(clippy::unwrap_used, clippy::expect_used)]

use serde_json::{Value, json};
use zarr_virtual::{ArrayMeta, ChunkKeyEncoding, ErrorKind, ZarrVersion};

const SEED: u64 = 202612130152;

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

fn valid_v3_doc(shape: &[u64], chunk_shape: &[u64]) -> Value {
    json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": shape,
        "data_type": "float32",
        "chunk_grid": {
            "name": "regular",
            "configuration": { "chunk_shape": chunk_shape }
        },
        "chunk_key_encoding": {
            "name": "default",
            "configuration": { "separator": "/" }
        },
        "fill_value": 0.0,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
    })
}

fn valid_v2_doc(shape: &[u64], chunks: &[u64]) -> Value {
    json!({
        "zarr_format": 2,
        "shape": shape,
        "chunks": chunks,
        "dtype": "<f4",
        "compressor": null,
        "fill_value": 0.0,
        "order": "C",
        "filters": null
    })
}

#[test]
fn seeded_valid_v3_and_v2_metadata_round_trip() {
    let mut rng = SplitMix64(SEED);
    let mut checked = 0usize;

    for rank in 0usize..=5 {
        for _ in 0..20 {
            let shape: Vec<u64> = (0..rank)
                .map(|_| {
                    if rng.range(0, 5) == 0 {
                        0 // zero-extent arrays are valid when chunk_shape is positive
                    } else {
                        rng.range(1, 1024)
                    }
                })
                .collect();
            let chunk_shape: Vec<u64> = (0..rank).map(|_| rng.range(1, 128)).collect();

            // v3 with matching dimension_names and alternating encodings/separators
            let mut v3 = valid_v3_doc(&shape, &chunk_shape);
            let dim_names: Vec<Value> = (0..rank)
                .map(|d| {
                    if rng.range(0, 2) == 0 {
                        Value::Null
                    } else {
                        json!(format!("d{d}"))
                    }
                })
                .collect();
            v3["dimension_names"] = Value::Array(dim_names);
            let use_v2_enc = rng.range(0, 1) == 1;
            let sep = if rng.range(0, 1) == 1 { "." } else { "/" };
            v3["chunk_key_encoding"] = json!({
                "name": if use_v2_enc { "v2" } else { "default" },
                "configuration": { "separator": sep }
            });

            let meta_v3 = ArrayMeta::from_v3_value(&v3)
                .unwrap_or_else(|e| panic!("valid v3 rank={rank} rejected: {e}"));
            assert_eq!(meta_v3.version, ZarrVersion::V3);
            assert_eq!(meta_v3.shape, shape);
            assert_eq!(meta_v3.chunk_shape, chunk_shape);
            assert_eq!(meta_v3.dimension_names.as_ref().map(Vec::len), Some(rank));
            let expected_sep = sep.chars().next().unwrap();
            let expected_enc = if use_v2_enc {
                ChunkKeyEncoding::V2 {
                    separator: expected_sep,
                }
            } else {
                ChunkKeyEncoding::Default {
                    separator: expected_sep,
                }
            };
            assert_eq!(meta_v3.chunk_key, expected_enc);

            // v2 with valid dimension_separator and filters
            let mut v2 = valid_v2_doc(&shape, &chunk_shape);
            v2["dimension_separator"] = json!(sep);
            if rng.range(0, 1) == 1 {
                v2["filters"] = json!([{"id": "delta", "dtype": "<f4"}]);
            }
            let meta_v2 = ArrayMeta::from_v2_value(&v2, None)
                .unwrap_or_else(|e| panic!("valid v2 rank={rank} rejected: {e}"));
            assert_eq!(meta_v2.version, ZarrVersion::V2);
            assert_eq!(meta_v2.shape, shape);
            assert_eq!(meta_v2.chunk_shape, chunk_shape);
            assert_eq!(
                meta_v2.chunk_key,
                ChunkKeyEncoding::V2 {
                    separator: expected_sep
                }
            );
            checked += 2;
        }
    }

    assert_eq!(checked, 240);
}

#[test]
fn seeded_zero_chunk_dimensions_are_rejected_v3_and_v2() {
    let mut rng = SplitMix64(SEED ^ 0x1111_2222_3333_4444);
    let mut failures = Vec::new();
    let mut total = 0usize;

    for rank in 1usize..=5 {
        for _ in 0..24 {
            let shape: Vec<u64> = (0..rank).map(|_| rng.range(0, 256)).collect();
            let mut chunk_shape: Vec<u64> = (0..rank).map(|_| rng.range(1, 64)).collect();
            let zero_axis = (rng.next() as usize) % rank;
            chunk_shape[zero_axis] = 0;

            let v3 = valid_v3_doc(&shape, &chunk_shape);
            total += 1;
            match ArrayMeta::from_v3_value(&v3) {
                Err(e) if e.kind() == ErrorKind::InvalidMetadata => {}
                other => failures.push(format!(
                    "v3 rank={rank} zero_axis={zero_axis} chunk_shape={chunk_shape:?}: got {other:?}"
                )),
            }

            let v2 = valid_v2_doc(&shape, &chunk_shape);
            total += 1;
            match ArrayMeta::from_v2_value(&v2, None) {
                Err(e) if e.kind() == ErrorKind::InvalidMetadata => {}
                other => failures.push(format!(
                    "v2 rank={rank} zero_axis={zero_axis} chunks={chunk_shape:?}: got {other:?}"
                )),
            }
        }
    }

    assert!(
        failures.is_empty(),
        "zero-chunk oracle failed {}/{total} cases; first 5:\n{}",
        failures.len(),
        failures
            .iter()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn seeded_v3_dimension_names_rank_mismatch_is_rejected() {
    let mut rng = SplitMix64(SEED ^ 0x5555_6666_7777_8888);
    let mut failures = Vec::new();
    let mut total = 0usize;

    for rank in 0usize..=5 {
        for _ in 0..20 {
            let shape: Vec<u64> = (0..rank).map(|_| rng.range(1, 128)).collect();
            let chunk_shape: Vec<u64> = (0..rank).map(|_| rng.range(1, 32)).collect();
            let bad_len = if rank == 0 {
                rng.range(1, 4) as usize
            } else if rng.range(0, 1) == 0 {
                rank - 1
            } else {
                rank + rng.range(1, 3) as usize
            };
            let names: Vec<Value> = (0..bad_len).map(|i| json!(format!("d{i}"))).collect();

            let mut v3 = valid_v3_doc(&shape, &chunk_shape);
            v3["dimension_names"] = Value::Array(names);

            total += 1;
            match ArrayMeta::from_v3_value(&v3) {
                Err(e) if e.kind() == ErrorKind::InvalidMetadata => {}
                other => failures.push(format!(
                    "v3 rank={rank} dimension_names.len={bad_len}: got {other:?}"
                )),
            }
        }
    }

    assert!(
        failures.is_empty(),
        "dimension_names rank oracle failed {}/{total} cases; first 5:\n{}",
        failures.len(),
        failures
            .iter()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn malformed_typed_fields_are_rejected_v3_and_v2() {
    let mut failures = Vec::new();
    let mut total = 0usize;

    let check_v3_invalid =
        |label: &str, doc: Value, failures: &mut Vec<String>, total: &mut usize| {
            *total += 1;
            match ArrayMeta::from_v3_value(&doc) {
                Err(e) if e.kind() == ErrorKind::InvalidMetadata => {}
                other => {
                    failures.push(format!(
                        "v3 {label}: expected InvalidMetadata, got {other:?}"
                    ));
                }
            }
        };

    // v3 zarr_format wrong types
    for (label, bad_val) in [
        ("zarr_format string", json!("3")),
        ("zarr_format bool", json!(true)),
        ("zarr_format null", Value::Null),
        ("zarr_format negative", json!(-3)),
        ("zarr_format float", json!(3.5)),
        ("zarr_format array", json!([3])),
    ] {
        let mut doc = valid_v3_doc(&[4, 4], &[2, 2]);
        doc["zarr_format"] = bad_val;
        check_v3_invalid(label, doc, &mut failures, &mut total);
    }

    // v3 node_type wrong types
    for (label, bad_val) in [
        ("node_type int", json!(123)),
        ("node_type bool", json!(true)),
        ("node_type null", Value::Null),
        ("node_type array", json!(["array"])),
    ] {
        let mut doc = valid_v3_doc(&[4, 4], &[2, 2]);
        doc["node_type"] = bad_val;
        check_v3_invalid(label, doc, &mut failures, &mut total);
    }

    // v3 chunk_key_encoding malformed shapes/types
    for (label, bad_val) in [
        ("chunk_key_encoding int", json!(123)),
        ("chunk_key_encoding string", json!("default")),
        ("chunk_key_encoding array", json!([])),
        ("chunk_key_encoding empty object", json!({})),
        ("chunk_key_encoding non-string name", json!({"name": 123})),
        ("chunk_key_encoding null name", json!({"name": null})),
        (
            "chunk_key_encoding non-object configuration",
            json!({"name": "default", "configuration": 123}),
        ),
        (
            "chunk_key_encoding string configuration",
            json!({"name": "v2", "configuration": "."}),
        ),
        (
            "chunk_key_encoding non-string separator",
            json!({"name": "default", "configuration": {"separator": 1}}),
        ),
    ] {
        let mut doc = valid_v3_doc(&[4, 4], &[2, 2]);
        doc["chunk_key_encoding"] = bad_val;
        check_v3_invalid(label, doc, &mut failures, &mut total);
    }

    let check_v2_invalid =
        |label: &str, doc: Value, failures: &mut Vec<String>, total: &mut usize| {
            *total += 1;
            match ArrayMeta::from_v2_value(&doc, None) {
                Err(e) if e.kind() == ErrorKind::InvalidMetadata => {}
                other => failures.push(format!(
                    "v2 {label}: expected InvalidMetadata, got {other:?}"
                )),
            }
        };

    // v2 zarr_format wrong types
    for (label, bad_val) in [
        ("zarr_format string", json!("2")),
        ("zarr_format bool", json!(false)),
        ("zarr_format null", Value::Null),
        ("zarr_format negative", json!(-2)),
        ("zarr_format float", json!(2.5)),
    ] {
        let mut doc = valid_v2_doc(&[4, 4], &[2, 2]);
        doc["zarr_format"] = bad_val;
        check_v2_invalid(label, doc, &mut failures, &mut total);
    }

    // v2 dimension_separator wrong types/values
    for (label, bad_val) in [
        ("dimension_separator int", json!(123)),
        ("dimension_separator bool", json!(true)),
        ("dimension_separator null", Value::Null),
        ("dimension_separator array", json!(["."])),
        ("dimension_separator object", json!({})),
        ("dimension_separator empty string", json!("")),
        ("dimension_separator backslash", json!("\\")),
    ] {
        let mut doc = valid_v2_doc(&[4, 4], &[2, 2]);
        doc["dimension_separator"] = bad_val;
        check_v2_invalid(label, doc, &mut failures, &mut total);
    }

    // v2 filters wrong types (must be null or array, never silently dropped)
    for (label, bad_val) in [
        ("filters object", json!({"id": "delta"})),
        ("filters string", json!("delta")),
        ("filters int", json!(42)),
        ("filters bool", json!(true)),
    ] {
        let mut doc = valid_v2_doc(&[4, 4], &[2, 2]);
        doc["filters"] = bad_val;
        check_v2_invalid(label, doc, &mut failures, &mut total);
    }

    assert!(
        failures.is_empty(),
        "malformed-fields oracle failed {}/{total} cases:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Regression oracle for #58 (part 1): Zarr v3 mandatory unknown extensions
/// (`must_understand: true`) and unsupported non-empty `storage_transformers` must be rejected.
#[test]
#[ignore = "tracks #58: Zarr v3 parser ignores mandatory extensions and storage_transformers"]
fn v3_rejects_mandatory_unknown_extensions_and_storage_transformers_58() {
    let mut doc = valid_v3_doc(&[4, 4], &[2, 2]);
    doc["custom_layout"] = json!({"must_understand": true, "configuration": {}});
    let err = ArrayMeta::from_v3_value(&doc)
        .expect_err("mandatory unknown Zarr v3 extension must be rejected");
    assert_eq!(err.kind(), ErrorKind::Unsupported);

    let mut doc2 = valid_v3_doc(&[4, 4], &[2, 2]);
    doc2["storage_transformers"] = json!([{"name": "sharding_indexed", "configuration": {}}]);
    let err2 = ArrayMeta::from_v3_value(&doc2)
        .expect_err("unsupported non-empty storage_transformers must be rejected");
    assert_eq!(err2.kind(), ErrorKind::Unsupported);
}

/// Regression oracle for #58 (part 2): Zarr v3 shorthand string `chunk_key_encoding`
/// (`"default"` -> `/`, `"v2"` -> `.`) must be accepted.
#[test]
#[ignore = "tracks #58: Zarr v3 parser rejects valid shorthand chunk_key_encoding strings"]
fn v3_accepts_shorthand_chunk_key_encoding_58() {
    let mut doc_def = valid_v3_doc(&[4, 4], &[2, 2]);
    doc_def["chunk_key_encoding"] = json!("default");
    let meta_def = ArrayMeta::from_v3_value(&doc_def)
        .expect("shorthand chunk_key_encoding=\"default\" is valid Zarr v3");
    assert_eq!(
        meta_def.chunk_key,
        ChunkKeyEncoding::Default { separator: '/' }
    );

    let mut doc_v2 = valid_v3_doc(&[4, 4], &[2, 2]);
    doc_v2["chunk_key_encoding"] = json!("v2");
    let meta_v2 = ArrayMeta::from_v3_value(&doc_v2)
        .expect("shorthand chunk_key_encoding=\"v2\" is valid Zarr v3");
    assert_eq!(meta_v2.chunk_key, ChunkKeyEncoding::V2 { separator: '.' });
}
