use super::*;
use crate::error::ErrorKind;
use crate::memory::MemoryStore;
use crate::policy::{LocalTargets, RemoteTargets, UrlPrefix};
use crate::store::GetRange;
use crate::testutil::{Call, RecordingStore, br, get, get_many, run};

fn parse(
    inner: MemoryStore,
    manifest_uri: &str,
    json: &[u8],
) -> Result<KerchunkStore<MemoryStore>, Error> {
    KerchunkStore::builder(inner)
        .manifest_uri(manifest_uri)
        .parse(json)
}

#[test]
fn kerchunk_v1_parses_templates_base64_relative_uris_interns_and_reads_chunk_bytes() {
    // Two f32 chunks stored contiguously inside a virtual granule.nc, plus one inline base64
    // chunk and one whole-object chunk.
    let mk_chunk =
        |vals: [f32; 4]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let c0 = mk_chunk([1.5, 2.5, 3.5, 4.5]);
    let c1 = mk_chunk([10.5, 20.5, 30.5, 40.5]);
    let c2 = mk_chunk([5.5, 6.5, 7.5, 8.5]);
    let c3 = mk_chunk([50.5, 60.5, 70.5, 80.5]);

    let mut nc_blob = Vec::new();
    nc_blob.extend_from_slice(&c0);
    nc_blob.extend_from_slice(&c1);

    let mut mem = MemoryStore::new();
    mem.insert("https://cdn.example/data/granule.nc", nc_blob);
    mem.insert("https://cdn.example/refs/whole.bin", c3.clone());
    let backing = RecordingStore::new(mem, Origin::Remote);

    let c2_b64 = format!(
        "base64:{}",
        base64::engine::general_purpose::STANDARD.encode(&c2)
    );
    let zgroup = r#"{"zarr_format":2}"#;
    let zarray = r#"{"zarr_format":2,"shape":[4,4],"chunks":[2,2],"dtype":"<f4","fill_value":"NaN","order":"C","dimension_separator":".","filters":[{"id":"fletcher32"}],"compressor":{"id":"zlib","level":6}}"#;
    let zattrs = r#"{"_ARRAY_DIMENSIONS":["y","x"],"units":"K"}"#;

    let manifest = serde_json::json!({
        "version": 1,
        "templates": {
            "cdn": "https://cdn.example/data"
        },
        "refs": {
            ".zgroup": zgroup,
            "temp/.zarray": zarray,
            "temp/.zattrs": zattrs,
            "temp/0.0": ["{{cdn}}/granule.nc", 0, c0.len()],
            "temp/0.1": ["{{cdn}}/granule.nc", c0.len(), c1.len()],
            "temp/1.0": c2_b64,
            "temp/1.1": ["./whole.bin"]
        }
    });
    let manifest_bytes = serde_json::to_vec(&manifest).unwrap();

    let kstore = KerchunkStore::builder(backing)
        .manifest_uri("https://cdn.example/refs/manifest.json?sig=abc")
        .endpoints(EndpointPolicy::default())
        .parse(&manifest_bytes)
        .unwrap();
    assert_eq!(kstore.origin(), Origin::Remote);
    assert_eq!(kstore.ref_count(), 7);

    // Both temp/0.0 and temp/0.1 resolved the same URI and share a single Arc<str>.
    assert_eq!(kstore.unique_external_uris(), 2);
    let loc0 = run(kstore.resolve("temp/0.0")).unwrap().unwrap();
    let loc1 = run(kstore.resolve("temp/0.1")).unwrap().unwrap();
    match (loc0, loc1) {
        (
            ChunkLocation::External {
                uri: u0,
                range: Some(r0),
            },
            ChunkLocation::External {
                uri: u1,
                range: Some(r1),
            },
        ) => {
            assert_eq!(u0.as_ref(), "https://cdn.example/data/granule.nc");
            assert!(Arc::ptr_eq(&u0, &u1), "external URIs must be interned");
            assert_eq!((r0, r1), (br(0, 16), br(16, 16)));
        }
        other => panic!("unexpected locations: {other:?}"),
    }
    // The relative whole-object target resolved against the manifest URI (query dropped).
    assert_eq!(
        run(kstore.resolve("temp/1.1")).unwrap(),
        Some(ChunkLocation::External {
            uri: Arc::from("https://cdn.example/refs/whole.bin"),
            range: None,
        })
    );
    assert_eq!(
        run(kstore.resolve("temp/1.0")).unwrap(),
        Some(ChunkLocation::Inline(Bytes::from(c2.clone())))
    );
    assert!(matches!(kstore.meta, MetaMode::InlineV2 { .. }));

    // Open via both direct open_hierarchy() and the generic ZarrHierarchy::open(): neither touches
    // the backend (all metadata is inline; `.zmetadata` is synthesized).
    let h_fast = run(kstore.open_hierarchy()).unwrap();
    let h_open = run(ZarrHierarchy::open(&kstore, kstore.limits())).unwrap();
    assert_eq!(h_fast.array("temp").unwrap().shape, vec![4, 4]);
    assert_eq!(h_open.array("temp").unwrap().shape, vec![4, 4]);
    assert_eq!(kstore.inner().call_count(), 0);

    let meta = h_fast.array("temp").unwrap();
    assert_eq!(meta.chunk_key.key(&[0, 1]), "0.1");
    assert_eq!(meta.attributes["units"], "K");
    assert_eq!(meta.codecs.len(), 2);

    // Every kind of reference resolves to the exact bytes: byte-range, byte-range, inline
    // base64, and whole-object (relative `./whole.bin` resolved against the manifest URI).
    let payloads = get_many(&kstore, &["temp/0.0", "temp/0.1", "temp/1.0", "temp/1.1"]).unwrap();
    assert_eq!(payloads[0].as_deref(), Some(c0.as_slice()));
    assert_eq!(payloads[1].as_deref(), Some(c1.as_slice()));
    assert_eq!(payloads[2].as_deref(), Some(c2.as_slice()));
    assert_eq!(payloads[3].as_deref(), Some(c3.as_slice()));
    // The two granule ranges were coalesced into one external range read; the inline chunk cost
    // nothing.
    let mut calls = kstore.inner().take_calls();
    calls.sort_by(|a, b| a.target().cmp(b.target()));
    assert_eq!(
        calls,
        vec![
            Call::ExternalRanges(
                "https://cdn.example/data/granule.nc".into(),
                vec![br(0, 16), br(16, 16)]
            ),
            Call::External("https://cdn.example/refs/whole.bin".into(), None),
        ]
    );
    assert_eq!(get(&kstore, "temp/0.1").unwrap().unwrap(), c1);
    // A key the manifest does not list is a hole.
    assert_eq!(get(&kstore, "temp/9.9").unwrap(), None);
}

#[test]
fn kerchunk_rejects_bad_version_unknown_template_and_preserves_local_ssrf_path() {
    let bad_ver = br#"{"version":2,"refs":{}}"#;
    let err = parse(MemoryStore::new(), "https://example.com/refs.json", bad_ver).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");

    let bad_tmpl = br#"{"version":1,"refs":{"a/0.0":["{{nope}}/x.nc",0,4]}}"#;
    let err = parse(
        MemoryStore::new(),
        "https://example.com/refs.json",
        bad_tmpl,
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidMetadata, "{err}");

    // Absolute local path must NOT be turned into https://example.com/etc/passwd!
    let ssrf = br#"{"version":1,"refs":{"a/0.0":["/etc/passwd",0,16]}}"#;
    let mut mem = MemoryStore::new();
    mem.insert("/etc/passwd", b"root:x:0:0:root:/root".to_vec());
    let ks = KerchunkStore::builder(RecordingStore::new(mem, Origin::Local))
        .manifest_uri("https://example.com/dir/refs.json")
        .parse(ssrf)
        .unwrap();
    let loc = run(ks.resolve("a/0.0")).unwrap().unwrap();
    assert!(matches!(
        loc,
        ChunkLocation::External { ref uri, range: Some(r) } if uri.as_ref() == "/etc/passwd" && r == br(0, 16)
    ));
    // ...and the preserved local path is refused for this remote manifest.
    assert_eq!(get(&ks, "a/0.0").unwrap_err().kind(), ErrorKind::Forbidden);
    assert_eq!(ks.inner().call_count(), 0);
}

#[test]
fn kerchunk_allowlist_comes_from_policy_and_blocks_other_targets() {
    let mut mem = MemoryStore::new();
    mem.insert("https://ok.example/a.bin", vec![1u8, 2, 3, 4]);
    mem.insert("https://evil.example/a.bin", vec![9u8, 9, 9, 9]);
    let manifest = br#"{"version":1,"refs":{
        "a/0":["https://ok.example/a.bin",0,4],
        "a/1":["https://evil.example/a.bin",0,4],
        "a/2":["https://ok.example/a.bin"]}}"#;
    let policy = EndpointPolicy::default().remote_targets(RemoteTargets::Prefixes(vec![
        UrlPrefix::new("https://ok.example/").unwrap(),
    ]));
    let ks = KerchunkStore::builder(RecordingStore::new(mem, Origin::Remote))
        .manifest_uri("https://ok.example/refs.json")
        .endpoints(policy.clone())
        .parse(manifest)
        .unwrap();
    assert_eq!(ks.policy(), &policy);
    assert_eq!(get(&ks, "a/0").unwrap().unwrap(), vec![1, 2, 3, 4]);
    assert_eq!(get(&ks, "a/2").unwrap().unwrap(), vec![1, 2, 3, 4]);
    ks.inner().take_calls();
    assert_eq!(get(&ks, "a/1").unwrap_err().kind(), ErrorKind::Forbidden);
    assert_eq!(
        get_many(&ks, &["a/0", "a/1"]).unwrap_err().kind(),
        ErrorKind::Forbidden
    );
    assert_eq!(ks.inner().call_count(), 0, "denied reads hit the backend");
}

#[test]
fn kerchunk_manifest_cap_and_chunk_cap_come_from_limits() {
    let manifest = br#"{"version":1,"refs":{"a/0":["https://x.example/a.bin",0,64]}}"#;
    let tiny = ReadLimits::default().with_max_kerchunk_manifest_bytes(8);
    let err = KerchunkStore::builder(MemoryStore::new())
        .manifest_uri("https://x.example/r.json")
        .limits(tiny)
        .parse(manifest)
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    // At the cap exactly, the manifest parses.
    let exact = ReadLimits::default().with_max_kerchunk_manifest_bytes(manifest.len());
    assert!(
        KerchunkStore::builder(MemoryStore::new())
            .limits(exact)
            .parse(manifest)
            .is_ok()
    );

    let mut mem = MemoryStore::new();
    mem.insert("https://x.example/a.bin", vec![0u8; 64]);
    let small_chunks = ReadLimits::default().with_max_chunk_bytes(32);
    let ks = KerchunkStore::builder(RecordingStore::new(mem, Origin::Remote))
        .manifest_uri("https://x.example/r.json")
        .limits(small_chunks)
        .parse(manifest)
        .unwrap();
    assert_eq!(ks.limits().max_chunk_bytes(), 32);
    assert_eq!(
        get(&ks, "a/0").unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        get_many(&ks, &["a/0"]).unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        ks.inner().call_count(),
        0,
        "the cap is checked before reading"
    );
}

#[test]
fn kerchunk_lists_directories_and_synthesizes_consolidated_metadata() {
    let manifest = br#"{"version":1,"refs":{
        ".zgroup":"{\"zarr_format\":2}",
        "g/.zgroup":{"zarr_format":2},
        "g/v/.zarray":"{\"zarr_format\":2,\"shape\":[1],\"chunks\":[1],\"dtype\":\"|u1\",\"compressor\":null}",
        "g/v/0":"base64:AQ=="}}"#;
    let ks = parse(MemoryStore::new(), "refs.json", manifest).unwrap();
    assert_eq!(ks.ref_count(), 4);
    assert_eq!(ks.version(), ZarrVersion::V2);
    assert_eq!(run(ks.list_dir("")).unwrap().unwrap(), vec![".zgroup", "g"]);
    assert_eq!(
        run(ks.list_dir("g")).unwrap().unwrap(),
        vec![".zgroup", "v"]
    );
    assert_eq!(
        run(ks.list_dir("/g/")).unwrap().unwrap(),
        vec![".zgroup", "v"]
    );
    assert_eq!(
        run(ks.list_dir("g/v")).unwrap().unwrap(),
        vec![".zarray", "0"]
    );
    // A manifest is a complete listing: unknown prefixes are empty, not unlistable.
    assert_eq!(
        run(ks.list_dir("nope")).unwrap(),
        Some(Vec::<String>::new())
    );

    let consolidated = get(&ks, ".zmetadata").unwrap().unwrap();
    let mut mem = MemoryStore::new();
    mem.insert(".zmetadata", consolidated);
    let h = run(ZarrHierarchy::open(&mem, &ReadLimits::default())).unwrap();
    assert_eq!(h.discovery(), crate::hierarchy::Discovery::Consolidated);
    assert_eq!(h.array("g/v").unwrap().shape, vec![1]);
    assert!(h.group("g").is_some());
    assert_eq!(
        run(ks.open_hierarchy())
            .unwrap()
            .array("g/v")
            .unwrap()
            .shape,
        vec![1]
    );
    assert_eq!(get(&ks, "g/v/0").unwrap().unwrap(), vec![1]);
}

#[test]
fn kerchunk_gen_empty_or_null_ok_nonempty_unsupported_malformed_invalid() {
    let ok_null = br#"{"version":1,"refs":{".zgroup":"{\"zarr_format\":2}"},"gen":null}"#;
    assert!(parse(MemoryStore::new(), "m.json", ok_null).is_ok());

    let ok_empty = br#"{"version":1,"refs":{".zgroup":"{\"zarr_format\":2}"},"gen":[]}"#;
    assert!(parse(MemoryStore::new(), "m.json", ok_empty).is_ok());

    let unsupported = br#"{"version":1,"refs":{},"gen":[{"key":"a/{{i}}"}]}"#;
    assert_eq!(
        parse(MemoryStore::new(), "m.json", unsupported)
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );

    let malformed = br#"{"version":1,"refs":{},"gen":{"key":"a/0"}}"#;
    assert_eq!(
        parse(MemoryStore::new(), "m.json", malformed)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidMetadata
    );
}

#[test]
fn kerchunk_rejects_malformed_references() {
    let cases: [&[u8]; 8] = [
        br#"{"refs":{}}"#,
        br#"{"version":1}"#,
        br#"{"version":1,"refs":{"a":["u",1]}}"#,
        br#"{"version":1,"refs":{"a":["u",-1,2]}}"#,
        br#"{"version":1,"refs":{"a":"base64:!!!"}}"#,
        br#"{"version":1,"refs":{"a":["{{unclosed",0,1]}}"#,
        br#"{"version":"1","refs":{}}"#,
        br#"{"version":1,"refs":{"a":["u",18446744073709551615,1]}}"#,
    ];
    for bytes in cases {
        let err = parse(MemoryStore::new(), "m.json", bytes).unwrap_err();
        assert_eq!(
            err.kind(),
            ErrorKind::InvalidMetadata,
            "{}: {err}",
            String::from_utf8_lossy(bytes)
        );
    }
}

#[test]
fn relative_targets_resolve_against_manifest_location() {
    assert_eq!(
        resolve_target_uri("https://h.example/a/b/m.json?x=1", "../c/d.nc").unwrap(),
        "https://h.example/a/c/d.nc"
    );
    assert_eq!(
        resolve_target_uri("s3://bucket/dir/m.json", "d.nc").unwrap(),
        "s3://bucket/dir/d.nc"
    );
    assert_eq!(
        resolve_target_uri("/data/m.json", "d.nc").unwrap(),
        "/data/d.nc"
    );
    assert_eq!(
        resolve_target_uri("data/m.json", "../x/d.nc").unwrap(),
        "x/d.nc"
    );
    assert_eq!(
        resolve_target_uri("https://h.example/m.json", "s3://b/k").unwrap(),
        "s3://b/k"
    );
    // Relative targets with `://` inside query/fragment must still resolve against the manifest.
    assert_eq!(
        resolve_target_uri("https://h.example/a/b/m.json", "../c.nc?origin=https://x").unwrap(),
        "https://h.example/a/c.nc?origin=https://x"
    );
    // GDAL `/vsi*` remote manifests must preserve their origin and never collapse `://` or `/`.
    assert_eq!(
        resolve_target_uri("/vsicurl/https://h.example/a/b/m.json", "../c.nc").unwrap(),
        "/vsicurl/https://h.example/a/c.nc"
    );
    assert_eq!(
        resolve_target_uri("/vsis3/bucket/a/b/m.json", "../../../../c.nc").unwrap(),
        "/vsis3/bucket/c.nc"
    );
    assert_eq!(
        resolve_target_uri("m.json", "  ").unwrap_err().kind(),
        ErrorKind::InvalidMetadata
    );
    assert!(is_kerchunk_json_path("https://h/refs.json?sig=1"));
    assert!(!is_kerchunk_json_path("https://h/a/zarr.json"));
    assert!(!is_kerchunk_json_path("https://h/a.zarr"));
}

#[test]
fn local_manifest_relative_targets_need_an_explicit_local_policy() {
    let manifest = br#"{"version":1,"refs":{
        "a/0":["./x.bin",1,2],
        "a/1":["x.bin"]}}"#;
    let mut mem = MemoryStore::new();
    mem.insert("data/x.bin", vec![1u8, 2, 3, 4]);

    // Default policy: local targets are forbidden, before any backend read.
    let ks = KerchunkStore::builder(RecordingStore::new(mem.clone(), Origin::Local))
        .manifest_uri("data/m.json")
        .endpoints(EndpointPolicy::default())
        .parse(manifest)
        .unwrap();
    assert_eq!(ks.origin(), Origin::Local);
    assert_eq!(
        run(ks.resolve("a/0")).unwrap(),
        Some(ChunkLocation::External {
            uri: Arc::from("data/x.bin"),
            range: Some(br(1, 2)),
        })
    );
    for key in ["a/0", "a/1"] {
        assert_eq!(get(&ks, key).unwrap_err().kind(), ErrorKind::Forbidden);
    }
    assert_eq!(
        get_many(&ks, &["a/0", "a/1"]).unwrap_err().kind(),
        ErrorKind::Forbidden
    );
    assert_eq!(ks.inner().call_count(), 0);

    // Opting in with LocalTargets::AnyPath serves them.
    let ks = KerchunkStore::builder(RecordingStore::new(mem, Origin::Local))
        .manifest_uri("data/m.json")
        .endpoints(EndpointPolicy::default().local_targets(LocalTargets::AnyPath))
        .parse(manifest)
        .unwrap();
    assert_eq!(get(&ks, "a/0").unwrap().unwrap(), vec![2, 3]);
    assert_eq!(get(&ks, "a/1").unwrap().unwrap(), vec![1, 2, 3, 4]);
    assert_eq!(
        get_many(&ks, &["a/0", "a/1"]).unwrap(),
        vec![Some(vec![2, 3]), Some(vec![1, 2, 3, 4])]
    );
}

#[test]
fn get_external_reauthorizes_capabilities_minted_by_a_more_permissive_policy() {
    let metadata = "http://169.254.169.254/latest";
    let mut mem = MemoryStore::new();
    mem.insert(metadata, b"secret".to_vec());
    mem.insert("/etc/passwd", b"root".to_vec());

    let permissive = EndpointPolicy::default()
        .remote_targets(RemoteTargets::Unrestricted)
        .local_targets(LocalTargets::AnyPath);
    let private = permissive.authorize(Origin::Remote, metadata).unwrap();
    let local = permissive.authorize(Origin::Local, "/etc/passwd").unwrap();

    // The wrapper's own (default) policy applies, whoever minted the capability.
    let ks = KerchunkStore::builder(RecordingStore::new(mem.clone(), Origin::Local))
        .manifest_uri("https://cdn.example/m.json")
        .endpoints(EndpointPolicy::default())
        .parse(br#"{"version":1,"refs":{}}"#)
        .unwrap();
    for uri in [&private, &local] {
        let err = run(ks.get_external(uri, GetOptions::default())).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Forbidden, "{uri}");
        let err = run(ks.get_external_ranges(uri, &[br(0, 2)], GetOptions::default())).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Forbidden, "{uri}");
    }
    assert_eq!(ks.inner().call_count(), 0);

    // A wrapper whose policy allows the endpoint serves it (and still applies its limits).
    let ks = KerchunkStore::builder(RecordingStore::new(mem, Origin::Remote))
        .manifest_uri("https://cdn.example/m.json")
        .endpoints(EndpointPolicy::default().remote_targets(RemoteTargets::Unrestricted))
        .limits(ReadLimits::default().with_max_chunk_bytes(4))
        .parse(br#"{"version":1,"refs":{}}"#)
        .unwrap();
    let opts = GetOptions::default().with_range(GetRange::Bounded(br(0, 3)));
    let got = run(ks.get_external(&private, opts)).unwrap().unwrap();
    assert_eq!(&got.bytes[..], b"sec");
    assert_eq!(
        run(ks.get_external_ranges(&private, &[br(0, 2), br(4, 2)], GetOptions::default()))
            .unwrap(),
        Some(vec![Bytes::from_static(b"se"), Bytes::from_static(b"et")])
    );
    let err = run(ks.get_external(&private, GetOptions::default())).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    // Even a local-origin-minted capability stays refused: this store's manifest is remote.
    let err = run(ks.get_external(&local, GetOptions::default())).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Forbidden);
}

#[test]
fn duplicate_normalized_ref_keys_are_rejected() {
    // "/a/0" and "a/0" are distinct JSON keys that normalize to the same chunk.
    let manifest = br#"{"version":1,"refs":{"/a/0":"one","a/0":"two"}}"#;
    let err = parse(MemoryStore::new(), "https://x.example/r.json", manifest).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidMetadata);
}

#[test]
fn deep_metadata_key_cannot_blow_up_directory_index() {
    // One metadata key of 400 single-letter components: the manifest is ~800 bytes and must not
    // eagerly materialize ~160 KB of parent paths in a directory index at parse time.
    let key = format!("{}.zattrs", "a/".repeat(400));
    let manifest = format!(r#"{{"version":1,"refs":{{"{key}":"{{}}"}}}}"#);
    let limits = ReadLimits::default().with_max_kerchunk_manifest_bytes(manifest.len());
    let store = KerchunkStore::builder(MemoryStore::new())
        .limits(limits)
        .parse(manifest.as_bytes())
        .expect("on-demand list_dir should not require an eager directory index");
    assert_eq!(run(store.list_dir("")).unwrap().unwrap(), vec!["a"]);
    let leaf_parent = "a/".repeat(400);
    assert_eq!(
        run(store.list_dir(&leaf_parent)).unwrap().unwrap(),
        vec![".zattrs"]
    );
}

#[test]
fn synthesized_v2_consolidated_zmetadata_is_cached() {
    let manifest =
        br#"{"version":1,"refs":{".zgroup":"{\"zarr_format\":2}","a/.zattrs":"{\"x\":1}"}}"#;
    let store = KerchunkStore::builder(MemoryStore::new())
        .parse(manifest)
        .unwrap();
    let first = run(store.get(".zmetadata", GetOptions::default()))
        .unwrap()
        .unwrap()
        .bytes;
    let second = run(store.get(".zmetadata", GetOptions::default()))
        .unwrap()
        .unwrap()
        .bytes;
    assert_eq!(first, second);
    assert_eq!(
        first.as_ptr(),
        second.as_ptr(),
        "cached Bytes should share buffer"
    );
}

// zarr-virtual#83: zarr-python (Python's `json`) writes non-finite floats as bare tokens.
#[test]
fn bare_non_finite_tokens_are_accepted_decoded_and_served_verbatim() {
    use serde_json::json;
    // Exactly the text zarr-python 3.4.2 writes for `{"valid_range": [nan, inf, -inf]}`.
    let zattrs = "{\n  \"valid_range\": [\n    NaN,\n    Infinity,\n    -Infinity\n  ],\n  \"s\": \"NaN\",\n  \"big\": 123456789012345678901234567890\n}";
    // As `json.dump` writes a manifest: text references are JSON strings, object-valued
    // references carry the bare tokens in the manifest itself.
    let manifest = format!(
        r#"{{"version": 1, "refs": {{
            ".zgroup": "{{\"zarr_format\":2}}",
            ".zattrs": {zattrs_str},
            "t/.zarray": {{"zarr_format": 2, "shape": [2], "chunks": [2], "dtype": "<f8", "compressor": null, "fill_value": NaN, "order": "C", "filters": null}},
            "t/.zattrs": {{"lo": -Infinity, "hi": [Infinity, "Infinity"], "name": "-Infinity"}},
            "t/0": "NaN"
        }}}}"#,
        zattrs_str = serde_json::to_string(zattrs).unwrap()
    );
    let ks = parse(MemoryStore::new(), "refs.json", manifest.as_bytes()).unwrap();

    // Bytes are served as written (text references) or with the tokens still bare (objects).
    assert_eq!(get(&ks, ".zattrs").unwrap().unwrap(), zattrs.as_bytes());
    assert_eq!(
        String::from_utf8(get(&ks, "t/.zattrs").unwrap().unwrap()).unwrap(),
        r#"{"hi":[Infinity,"Infinity"],"lo":-Infinity,"name":"-Infinity"}"#
    );
    assert!(
        String::from_utf8(get(&ks, "t/.zarray").unwrap().unwrap())
            .unwrap()
            .contains(r#""fill_value":NaN,"#)
    );
    // A chunk that happens to spell a token is data, not metadata.
    assert_eq!(get(&ks, "t/0").unwrap().unwrap(), b"NaN");

    // The typed view spells them as Zarr's strings.
    let check = |h: &ZarrHierarchy| {
        assert_eq!(
            json!(h.group("").unwrap().attributes),
            json!({"valid_range": ["NaN", "Infinity", "-Infinity"], "s": "NaN", "big": 1.2345678901234568e29})
        );
        let t = h.array("t").unwrap();
        assert_eq!(
            json!(t.attributes),
            json!({"lo": "-Infinity", "hi": ["Infinity", "Infinity"], "name": "-Infinity"})
        );
        assert_eq!(t.fill_value, Some(json!("NaN")));
    };
    check(&run(ks.open_hierarchy()).unwrap());

    // The synthesized `.zmetadata` splices the documents in as they are served.
    let consolidated = get(&ks, ".zmetadata").unwrap().unwrap();
    let text = String::from_utf8(consolidated.clone()).unwrap();
    assert!(text.starts_with(r#"{"metadata":{".zattrs":{"#), "{text}");
    assert!(
        text.ends_with(r#"},"zarr_consolidated_format":1}"#),
        "{text}"
    );
    assert!(
        text.contains(&format!(
            r#"".zattrs":{zattrs},".zgroup":{{"zarr_format":2}},"t/.zarray":"#
        )),
        "{text}"
    );
    assert!(
        text.contains(
            r#""t/.zattrs":{"hi":[Infinity,"Infinity"],"lo":-Infinity,"name":"-Infinity"}"#
        ),
        "{text}"
    );
    let mut mem = MemoryStore::new();
    mem.insert(".zmetadata", consolidated);
    check(&run(ZarrHierarchy::open(&mem, &ReadLimits::default())).unwrap());

    // Metadata outside the manifest goes through the same parser when the hierarchy is walked.
    let mut mem = MemoryStore::new();
    mem.insert("meta/zattrs.json", zattrs.as_bytes().to_vec());
    let external =
        br#"{"version":1,"refs":{".zgroup":"{\"zarr_format\":2}",".zattrs":["meta/zattrs.json"]}}"#;
    let ks = KerchunkStore::builder(mem)
        .manifest_uri("refs.json")
        .endpoints(EndpointPolicy::default().local_targets(LocalTargets::AnyPath))
        .parse(external)
        .unwrap();
    let h = run(ks.open_hierarchy()).unwrap();
    assert_eq!(
        h.group("").unwrap().attributes["valid_range"],
        json!(["NaN", "Infinity", "-Infinity"])
    );
}

#[test]
fn non_finite_tokens_under_duplicate_keys_follow_the_last_member() {
    // Valid for `json.loads` and `serde_json` alike (last member wins): the dropped `NaN` must
    // neither fail the manifest nor leak into what is served.
    for (zattrs, served) in [
        (r#"{"x":NaN,"x":1}"#, r#"{"x":1}"#),
        (r#"{"x":1,"x":NaN}"#, r#"{"x":NaN}"#),
        (
            r#"{"x":NaN,"s":"NaN","x":"NaN"}"#,
            r#"{"s":"NaN","x":"NaN"}"#,
        ),
    ] {
        let manifest = format!(
            r#"{{"version":1,"refs":{{".zgroup":"{{\"zarr_format\":2}}",".zattrs":{zattrs}}}}}"#
        );
        let ks = parse(MemoryStore::new(), "refs.json", manifest.as_bytes()).unwrap();
        assert_eq!(
            get(&ks, ".zattrs").unwrap().unwrap(),
            served.as_bytes(),
            "{zattrs}"
        );
    }
    // The reviewer's document, as is.
    let manifest = br#"{"version":1,"refs":{".zattrs":{"x":NaN,"x":1}}}"#;
    let ks = parse(MemoryStore::new(), "refs.json", manifest).unwrap();
    assert_eq!(get(&ks, ".zattrs").unwrap().unwrap(), br#"{"x":1}"#[..]);
    // A token that is dropped in favour of a real reference is not "a token as a reference".
    let manifest = br#"{"version":1,"refs":{"a/0":NaN,"a/0":"abc"}}"#;
    let ks = parse(MemoryStore::new(), "refs.json", manifest).unwrap();
    assert_eq!(get(&ks, "a/0").unwrap().unwrap(), b"abc"[..]);
}

#[test]
fn non_finite_tokens_are_only_values_of_metadata_and_nothing_else_is_relaxed() {
    let wrap = |refs: &str| {
        format!(r#"{{"version":1,"refs":{{".zgroup":"{{\"zarr_format\":2}}",{refs}}}}}"#)
    };
    let kind = |manifest: &str| {
        parse(MemoryStore::new(), "refs.json", manifest.as_bytes())
            .map(|_| ())
            .map_err(|e| e.kind())
    };
    assert_eq!(kind(&wrap(r#"".zattrs":{"a":NaN}"#)), Ok(()));
    assert_eq!(
        kind(&wrap(r#"".zattrs":"{\"a\":[NaN,-Infinity]}""#)),
        Ok(())
    );

    for bad in [
        // A token is never a reference, a reference part, or a template.
        wrap(r#""a/0":NaN"#),
        wrap(r#""a/0":Infinity"#),
        wrap(r#""a/0":[NaN]"#),
        wrap(r#""a/0":[NaN,0,1]"#),
        wrap(r#""a/0":["x.bin",NaN,1]"#),
        wrap(r#""a/0":["x.bin",0,Infinity]"#),
        wrap(r#""a/.zattrs":NaN"#),
        wrap(r#""a/0":{"a":NaN}"#),
        r#"{"version":NaN,"refs":{}}"#.to_string(),
        r#"{"version":1,"refs":NaN}"#.to_string(),
        r#"{"version":1,"templates":{"u":NaN},"refs":{}}"#.to_string(),
        // Anything Python's `json.loads` refuses is still refused, in the manifest ...
        wrap(r#"".zattrs":{"a":nan}"#),
        wrap(r#"".zattrs":{"a":+Infinity}"#),
        wrap(r#"".zattrs":{"a":-NaN}"#),
        wrap(r#"".zattrs":{"a":NaNfoo}"#),
        wrap(r#"".zattrs":{"a":Infinity1}"#),
        wrap(r#"".zattrs":{NaN:1}"#),
        wrap(r#"".zattrs":{"a":NaN,}"#),
        wrap(r#"".zattrs":{"a":[NaN NaN]}"#),
        // ... and in inline metadata documents.
        wrap(r#"".zattrs":"{\"a\":nan}""#),
        wrap(r#"".zattrs":"{\"a\":+Infinity}""#),
        wrap(r#"".zattrs":"{\"a\":NaNfoo}""#),
        wrap(r#"".zattrs":"{\"a\":Infinity1}""#),
        wrap(r#"".zattrs":"{NaN:1}""#),
        wrap(r#"".zattrs":"{\"a\":NaN,}""#),
        wrap(r#"".zattrs":"{\"a\":NaN} x""#),
    ] {
        assert_eq!(kind(&bad), Err(ErrorKind::InvalidMetadata), "{bad}");
    }
    // Structural members cannot be non-finite even where the JSON is accepted: such metadata
    // parses, and is refused when the hierarchy is opened, like any other bad value.
    for refs in [
        r#""t/.zarray":{"zarr_format":2,"shape":[NaN],"chunks":[1],"dtype":"|u1","compressor":null}"#,
        r#""t/.zarray":"{\"zarr_format\":NaN}""#,
    ] {
        let ks = parse(MemoryStore::new(), "refs.json", wrap(refs).as_bytes()).unwrap();
        assert_eq!(
            run(ks.open_hierarchy()).unwrap_err().kind(),
            ErrorKind::InvalidMetadata,
            "{refs}"
        );
    }
}

#[test]
fn coordinate_index_matches_checked_keys() {
    use serde_json::json;
    fn check<const N: usize>(v3: bool, sep: char) {
        let shape = vec![23; N];
        let chunks = vec![2; N];
        let (metadata, prefix, encoding) = if v3 {
            (
                json!({"zarr.json": {
                    "zarr_format":3, "node_type":"array", "shape":shape, "data_type":"uint8",
                    "chunk_grid":{"name":"regular","configuration":{"chunk_shape":chunks}},
                    "chunk_key_encoding":{"name":"default","configuration":{"separator":sep}},
                    "fill_value":0, "codecs":[{"name":"bytes"}]
                }}),
                "",
                ChunkKeyEncoding::Default { separator: sep },
            )
        } else {
            (
                json!({".zgroup":{"zarr_format":2}, "a/.zarray":{
                    "zarr_format":2, "shape":shape, "chunks":chunks, "dtype":"|u1",
                    "compressor":null, "filters":null, "order":"C", "fill_value":0,
                    "dimension_separator":sep
                }}),
                "a/",
                ChunkKeyEncoding::V2 { separator: sep },
            )
        };
        let mut refs = metadata;
        for (n, loc) in [
            json!(""),
            json!("base64:AQID"),
            json!(["s3://bucket/data", 12, 3]),
            json!(["s3://bucket/data", 15, 0]),
            json!(["s3://bucket/whole"]),
        ]
        .into_iter()
        .enumerate()
        {
            refs[format!("{prefix}{}", encoding.key(&[n as u64; N]))] = loc;
        }
        let last = std::array::from_fn::<_, N, _>(|i| 11 - i as u64);
        refs[format!("{prefix}{}", encoding.key(&last))] = json!(["s3://bucket/data", 15, 7]);
        let hole = format!("{prefix}{}", encoding.key(&[7; N]));
        for alias in ["07", "+7", "7/", "7.0"] {
            refs[hole.replacen('7', alias, 1)] = json!("wrong");
        }
        let store = parse(
            MemoryStore::new(),
            "refs.json",
            &serde_json::to_vec(&json!({"version":1,"refs":refs})).unwrap(),
        )
        .unwrap();
        let hierarchy = run(store.open_hierarchy()).unwrap();
        let array = hierarchy.array(prefix).unwrap();
        let index = store.coordinate_index::<N>(array).unwrap();
        let coords = [last, [7; N], [0; N], [2; N], [1; N], [3; N], [4; N], last];
        let mut out = Vec::new();
        index.resolve_coords_batch(&coords, &mut out).unwrap();
        let expected: Vec<_> = coords
            .iter()
            .map(|c| {
                let key = array.chunk_key(&c.map(|v| v as usize)).unwrap();
                run(store.resolve(&key)).unwrap()
            })
            .collect();
        assert_eq!(out, expected);
        assert!(out[1].is_none());
        assert_eq!(out.iter().flatten().count(), 7);
        index.resolve_coords_batch(&[], &mut out).unwrap();
        assert!(out.is_empty());
        for bad in [12, u64::MAX] {
            assert_eq!(
                index
                    .resolve_coords_batch(&[[bad; N]], &mut out)
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidInput
            );
        }
        assert_eq!(
            store.coordinate_index::<0>(array).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    for sep in ['/', '.'] {
        for v3 in [true, false] {
            check::<1>(v3, sep);
            check::<2>(v3, sep);
            check::<3>(v3, sep);
            check::<4>(v3, sep);
        }
    }
}

#[test]
fn float64_fill_roundtrip() {
    use crate::testutil::{assert_fill_bits, float64_fills};

    for fill in float64_fills() {
        // Object-valued metadata exercises Kerchunk's JSON re-serialization.
        let manifest = serde_json::to_vec(&serde_json::json!({
            "version": 1,
            "refs": {".zarray": {
                "zarr_format": 2, "shape": [1], "chunks": [1], "dtype": "<f8",
                "fill_value": fill, "order": "C", "filters": null, "compressor": null
            }}
        }))
        .unwrap();
        let store = parse(MemoryStore::new(), "refs.json", &manifest).unwrap();
        let hierarchy = run(store.open_hierarchy()).unwrap();
        assert_fill_bits(hierarchy.array("").unwrap().meta(), fill);
        let bytes = get(&store, ".zarray").unwrap().unwrap();
        assert_fill_bits(&crate::ArrayMeta::from_v2(&bytes, None).unwrap(), fill);
    }
}

#[test]
fn kerchunk_target_resolver_hook_preserves_relative_provenance_and_signed_query() {
    let manifest_uri = "https://cdn.example/data/refs.json?sig=abc&exp=999";
    let manifest = serde_json::to_vec(&serde_json::json!({
        "version": 1,
        "templates": { "sub": "tiles" },
        "refs": {
            "a/0": ["{{sub}}/chunk0.bin", 0, 4],
            "a/1": ["{{sub}}/chunk0.bin", 4, 4],
            "a/2": ["chunk2.bin?v=2", 0, 4],
            "a/3": ["https://cdn.example/other/abs.bin?own=1", 0, 4],
            "a/4": ["https://cdn.example/other/noquery.bin"]
        }
    }))
    .unwrap();

    let signed_resolver = |base: &str, expanded: &str| -> Result<String, Error> {
        let is_relative = !expanded.contains("://") && !expanded.starts_with('/');
        let mut resolved = resolve_target_uri(base, expanded)?;
        if is_relative
            && !expanded.contains('?')
            && let Some(idx) = base.find('?')
        {
            let query = base[idx..].split('#').next().unwrap_or("");
            resolved.push_str(query);
        }
        Ok(resolved)
    };

    let store = KerchunkStore::builder(MemoryStore::new())
        .manifest_uri(manifest_uri)
        .target_resolver(signed_resolver)
        .parse(&manifest)
        .unwrap();

    // Two refs resolving to the same signed URI are still interned once.
    assert_eq!(store.unique_external_uris(), 4);
    let loc0 = run(store.resolve("a/0")).unwrap().unwrap();
    let loc1 = run(store.resolve("a/1")).unwrap().unwrap();
    let loc2 = run(store.resolve("a/2")).unwrap().unwrap();
    let loc3 = run(store.resolve("a/3")).unwrap().unwrap();
    let loc4 = run(store.resolve("a/4")).unwrap().unwrap();

    match (&loc0, &loc1) {
        (ChunkLocation::External { uri: u0, .. }, ChunkLocation::External { uri: u1, .. }) => {
            assert_eq!(
                &**u0,
                "https://cdn.example/data/tiles/chunk0.bin?sig=abc&exp=999"
            );
            assert!(Arc::ptr_eq(u0, u1));
        }
        other => panic!("unexpected locations: {other:?}"),
    }
    match loc2 {
        ChunkLocation::External { uri, .. } => {
            assert_eq!(&*uri, "https://cdn.example/data/chunk2.bin?v=2");
        }
        other => panic!("unexpected loc2: {other:?}"),
    }
    match loc3 {
        ChunkLocation::External { uri, .. } => {
            assert_eq!(&*uri, "https://cdn.example/other/abs.bin?own=1");
        }
        other => panic!("unexpected loc3: {other:?}"),
    }
    match loc4 {
        ChunkLocation::External { uri, range: None } => {
            assert_eq!(&*uri, "https://cdn.example/other/noquery.bin");
        }
        other => panic!("unexpected loc4: {other:?}"),
    }

    // parse_with_target_resolver supports borrowing local state and rejecting raw inputs before
    // normalization removes dot segments.
    let mut seen = Vec::new();
    let traversal = serde_json::to_vec(&serde_json::json!({
        "version": 1,
        "refs": { "a/0": ["../secret.bin", 0, 4] }
    }))
    .unwrap();
    let err = KerchunkStore::builder(MemoryStore::new())
        .manifest_uri(manifest_uri)
        .parse_with_target_resolver(&traversal, |_base, expanded| {
            seen.push(expanded.to_string());
            if expanded.contains("..") {
                return Err(Error::forbidden(expanded, "relative traversal refused"));
            }
            resolve_target_uri(manifest_uri, expanded)
        })
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Forbidden);
    assert_eq!(seen, vec!["../secret.bin"]);

    // Empty and oversized hook outputs are rejected.
    let empty_err = KerchunkStore::builder(MemoryStore::new())
        .manifest_uri(manifest_uri)
        .target_resolver(|_, _| Ok("   ".into()))
        .parse(&manifest)
        .unwrap_err();
    assert_eq!(empty_err.kind(), ErrorKind::InvalidMetadata);

    let big_err = KerchunkStore::builder(MemoryStore::new())
        .manifest_uri(manifest_uri)
        .limits(ReadLimits::default().with_max_kerchunk_target_uri_bytes(32))
        .target_resolver(|_, _| Ok(format!("https://cdn.example/{}", "a".repeat(64))))
        .parse(&manifest)
        .unwrap_err();
    assert_eq!(big_err.kind(), ErrorKind::LimitExceeded);

    // KerchunkBuilder<S> preserves Send + Sync when S: Send + Sync.
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<KerchunkBuilder<MemoryStore>>();

    // Without a custom target_resolver, a short relative target against a long manifest_uri
    // still obeys the pre-resolution per-target cap (preserving existing behavior).
    let long_base = format!("https://cdn.example/{}/refs.json", "d".repeat(128));
    let rel_manifest = serde_json::to_vec(&serde_json::json!({
        "version": 1,
        "refs": { "a/0": ["c.bin", 0, 4] }
    }))
    .unwrap();
    let rel_store = KerchunkStore::builder(MemoryStore::new())
        .manifest_uri(&long_base)
        .limits(ReadLimits::default().with_max_kerchunk_target_uri_bytes(16))
        .parse(&rel_manifest)
        .unwrap();
    assert_eq!(rel_store.ref_count(), 1);
}

#[test]
fn kerchunk_retained_metadata_bytes_and_budget_enforcement() {
    let mut refs = serde_json::Map::new();
    refs.insert(".zgroup".into(), serde_json::json!(r#"{"zarr_format":2}"#));
    refs.insert(
        "a/.zarray".into(),
        serde_json::json!(
            r#"{"zarr_format":2,"shape":[200],"chunks":[1],"dtype":"|u1","compressor":null,"fill_value":0}"#
        ),
    );
    let long_target = format!("https://cdn.example/{}/data.nc", "p".repeat(1024));
    for i in 0..200u64 {
        refs.insert(format!("a/{i}"), serde_json::json!([long_target, i * 4, 4]));
    }
    let manifest = serde_json::to_vec(&serde_json::json!({
        "version": 1,
        "refs": refs
    }))
    .unwrap();

    let store = KerchunkStore::builder(MemoryStore::new())
        .manifest_uri("https://cdn.example/refs.json")
        .parse(&manifest)
        .unwrap();
    let before_synth = store.retained_metadata_bytes();
    assert!(before_synth > 1024);
    // The 1 KiB target URI is interned once across 200 refs, not charged 200 times.
    assert!(
        before_synth < 64 * 1024,
        "interned target should be charged once, got {before_synth}"
    );
    assert_eq!(store.unique_external_uris(), 1);

    // Lazily synthesizing `.zmetadata` is reflected in retained_metadata_bytes().
    let zmeta = get(&store, ".zmetadata").unwrap().unwrap();
    assert_eq!(store.retained_metadata_bytes(), before_synth + zmeta.len());

    // A tight parsed-metadata budget rejects the manifest during parse.
    let err = KerchunkStore::builder(MemoryStore::new())
        .manifest_uri("https://cdn.example/refs.json")
        .limits(ReadLimits::default().with_max_parsed_metadata_bytes(Some(before_synth / 2)))
        .parse(&manifest)
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");

    // Exact budget succeeds, and lazy `.zmetadata` synthesis fails cleanly when it would push
    // retained_metadata_bytes() past max_parsed_metadata_bytes.
    let tight_store = KerchunkStore::builder(MemoryStore::new())
        .manifest_uri("https://cdn.example/refs.json")
        .limits(ReadLimits::default().with_max_parsed_metadata_bytes(Some(before_synth)))
        .parse(&manifest)
        .unwrap();
    let err = get(&tight_store, ".zmetadata").unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");
    assert_eq!(err.key(), Some(".zmetadata"));
    assert_eq!(
        tight_store.retained_metadata_bytes(),
        before_synth,
        "failed .zmetadata synthesis must not cache or increase retained bytes"
    );
}

fn parse_at_retained_limit(inner: MemoryStore, manifest: &[u8]) -> KerchunkStore<MemoryStore> {
    let parse = |cap| {
        KerchunkStore::builder(inner.clone())
            .endpoints(EndpointPolicy::default().local_targets(LocalTargets::AnyPath))
            .limits(ReadLimits::default().with_max_parsed_metadata_bytes(cap))
            .parse(manifest)
    };
    let retained = parse(None).unwrap().retained_metadata_bytes();
    let store = parse(Some(retained)).unwrap();
    assert_eq!(store.retained_metadata_bytes(), retained);

    let err = parse(Some(retained - 1)).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    assert_eq!(
        err.limit_exceeded(),
        Some((retained as u64, (retained - 1) as u64))
    );
    store
}

#[test]
fn mixed_v2_metadata_fits_its_retained_budget() {
    let manifest =
        br#"{"version": 1, "refs": {".zgroup": "{\"zarr_format\":2}", ".zattrs": ["attrs"]}}"#;
    let store = parse_at_retained_limit(MemoryStore::from([("attrs", r#"{"a":1}"#)]), manifest);
    assert!(matches!(store.meta, MetaMode::External));
    assert!(get(&store, ".zmetadata").unwrap().is_none());
    let hierarchy = run(store.open_hierarchy()).unwrap();
    assert_eq!(hierarchy.version(), ZarrVersion::V2);
    assert_eq!(hierarchy.group("").unwrap().attributes["a"], 1);
}

#[test]
fn v3_root_with_inline_v2_metadata_fits_its_retained_budget() {
    let manifest = br#"{"version":1,"refs":{
        ".zgroup":{"zarr_format":2},
        ".zattrs":"base64:e30=",
        "/zarr.json":{"zarr_format":3,"node_type":"group","attributes":{"v":3}}
    }}"#;
    let store = parse_at_retained_limit(MemoryStore::new(), manifest);
    assert_eq!(store.version(), ZarrVersion::V3);
    assert_eq!(get(&store, ".zattrs").unwrap().unwrap(), b"{}"[..]);
    assert!(get(&store, ".zmetadata").unwrap().is_none());
    let hierarchy = run(store.open_hierarchy()).unwrap();
    assert_eq!(hierarchy.version(), ZarrVersion::V3);
    assert_eq!(hierarchy.group("").unwrap().attributes["v"], 3);
}

#[test]
fn late_external_metadata_keeps_only_inline_payload_bytes() {
    // Equal-length chunk keys give the same retained cost without any parsed v2 entries.
    let manifest = |name: &str| {
        let mut refs = serde_json::Map::new();
        for i in 0..32 {
            refs.insert(
                format!("a{i}/{name}"),
                serde_json::json!(r#"{"x":[1,2,3]}"#),
            );
        }
        refs.insert("z/.zarray".into(), serde_json::json!(["array", 0, 8]));
        serde_json::to_vec(&serde_json::json!({"version":1, "refs":refs})).unwrap()
    };
    let store = parse_at_retained_limit(MemoryStore::new(), &manifest(".zattrs"));
    let control = parse(MemoryStore::new(), "", &manifest("payload")).unwrap();
    assert_eq!(
        store.retained_metadata_bytes(),
        control.retained_metadata_bytes()
    );
}

#[test]
fn mixed_metadata_still_validates_inline_v2_json() {
    for manifest in [
        r#"{"version":1,"refs":{".zattrs":["attrs"],".zgroup":"{"}}"#,
        r#"{"version":1,"refs":{".zattrs":"{","zarr.json":{}}}"#,
    ] {
        let err = parse(MemoryStore::new(), "", manifest.as_bytes()).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidMetadata);
    }
}
