use super::*;
use crate::config::VirtualStoreConfig;
use crate::hierarchy::MemoryStore;
use crate::virtual_store::fetch_chunk_payloads;

fn run_async<F: std::future::Future>(fut: F) -> F::Output {
    futures_executor::block_on(fut)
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

    let mut backing = MemoryStore::new();
    backing.insert("https://cdn.example/data/granule.nc", nc_blob);
    backing.insert("https://cdn.example/refs/whole.bin", c3.clone());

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

    let kstore = KerchunkStore::from_json_bytes(
        backing,
        "https://cdn.example/refs/manifest.json?sig=abc",
        &manifest_bytes,
    )
    .unwrap();

    // Both temp/0.0 and temp/0.1 resolved the same URI and share a single Arc<str>.
    assert_eq!(kstore.unique_external_uris(), 2);
    let loc0 = run_async(kstore.resolve_chunk("temp/0.0"))
        .unwrap()
        .unwrap();
    let loc1 = run_async(kstore.resolve_chunk("temp/0.1"))
        .unwrap()
        .unwrap();
    match (loc0, loc1) {
        (ChunkLocation::ByteRange { uri: u0, .. }, ChunkLocation::ByteRange { uri: u1, .. }) => {
            assert_eq!(u0.as_ref(), "https://cdn.example/data/granule.nc");
            assert!(Arc::ptr_eq(&u0, &u1), "external URIs must be interned");
        }
        other => panic!("unexpected locations: {other:?}"),
    }

    // Open via both direct open_hierarchy() and standard ZarrHierarchy::open()!
    let h_fast = run_async(kstore.open_hierarchy()).unwrap();
    let h_open = run_async(ZarrHierarchy::open(&kstore)).unwrap();
    assert_eq!(h_fast.array("temp").unwrap().shape, vec![4, 4]);
    assert_eq!(h_open.array("temp").unwrap().shape, vec![4, 4]);

    let meta = h_fast.array("temp").unwrap();
    assert_eq!(meta.chunk_key.key(&[0, 1]), "0.1");
    assert_eq!(meta.attributes["units"], "K");
    assert_eq!(meta.codecs.len(), 2);

    // Every kind of reference resolves to the exact bytes: byte-range, byte-range, inline
    // base64, and whole-object (relative `./whole.bin` resolved against the manifest URI).
    let keys: Vec<String> = ["temp/0.0", "temp/0.1", "temp/1.0", "temp/1.1"]
        .iter()
        .map(|k| (*k).to_string())
        .collect();
    let payloads = run_async(fetch_chunk_payloads(&kstore, &keys, false, 4)).unwrap();
    assert_eq!(payloads[0].as_deref(), Some(c0.as_slice()));
    assert_eq!(payloads[1].as_deref(), Some(c1.as_slice()));
    assert_eq!(payloads[2].as_deref(), Some(c2.as_slice()));
    assert_eq!(payloads[3].as_deref(), Some(c3.as_slice()));
    assert_eq!(run_async(kstore.get("temp/0.1")).unwrap().unwrap(), c1);
}

#[test]
fn kerchunk_rejects_bad_version_unknown_template_and_preserves_local_ssrf_path() {
    let bad_ver = br#"{"version":2,"refs":{}}"#;
    let err = KerchunkStore::from_json_bytes(
        MemoryStore::new(),
        "https://example.com/refs.json",
        bad_ver,
    )
    .err()
    .unwrap();
    assert!(matches!(err, VirtualStoreError::UnsupportedVersion(2)));

    let bad_tmpl = br#"{"version":1,"refs":{"a/0.0":["{{nope}}/x.nc",0,4]}}"#;
    let err = KerchunkStore::from_json_bytes(
        MemoryStore::new(),
        "https://example.com/refs.json",
        bad_tmpl,
    )
    .err()
    .unwrap();
    assert!(matches!(err, VirtualStoreError::BadField { .. }), "{err}");

    // Absolute local path must NOT be turned into https://example.com/etc/passwd!
    let ssrf = br#"{"version":1,"refs":{"a/0.0":["/etc/passwd",0,16]}}"#;
    let ks = KerchunkStore::from_json_bytes(
        MemoryStore::new(),
        "https://example.com/dir/refs.json",
        ssrf,
    )
    .unwrap();
    let loc = run_async(ks.resolve_chunk("a/0.0")).unwrap().unwrap();
    assert!(matches!(
        loc,
        ChunkLocation::ByteRange { ref uri, .. } if uri.as_ref() == "/etc/passwd"
    ));
}

#[test]
fn kerchunk_allowlist_comes_from_config_and_blocks_other_targets() {
    let mut backing = MemoryStore::new();
    backing.insert("https://ok.example/a.bin", vec![1u8, 2, 3, 4]);
    backing.insert("https://evil.example/a.bin", vec![9u8, 9, 9, 9]);
    let manifest = br#"{"version":1,"refs":{
        "a/0":["https://ok.example/a.bin",0,4],
        "a/1":["https://evil.example/a.bin",0,4],
        "a/2":["https://ok.example/a.bin"]}}"#;
    let cfg = VirtualStoreConfig::default().with_allowed_url_prefixes(["https://ok.example/"]);
    let ks = KerchunkStore::from_json_bytes_with_config(
        backing,
        "https://ok.example/refs.json",
        manifest,
        cfg,
    )
    .unwrap();
    assert_eq!(run_async(ks.get("a/0")).unwrap().unwrap(), vec![1, 2, 3, 4]);
    assert_eq!(run_async(ks.get("a/2")).unwrap().unwrap(), vec![1, 2, 3, 4]);
    assert!(matches!(
        run_async(ks.get("a/1")),
        Err(VirtualStoreError::Forbidden(_))
    ));
}

#[test]
fn kerchunk_manifest_cap_and_chunk_cap_come_from_config() {
    let manifest = br#"{"version":1,"refs":{"a/0":["https://x.example/a.bin",0,64]}}"#;
    let tiny = VirtualStoreConfig::default().with_max_kerchunk_manifest_bytes(8);
    assert!(matches!(
        KerchunkStore::from_json_bytes_with_config(
            MemoryStore::new(),
            "https://x.example/r.json",
            manifest,
            tiny
        ),
        Err(VirtualStoreError::CapExceeded { .. })
    ));
    let small_chunks = VirtualStoreConfig::default().with_max_chunk_bytes(32);
    let ks = KerchunkStore::from_json_bytes_with_config(
        MemoryStore::new(),
        "https://x.example/r.json",
        manifest,
        small_chunks,
    )
    .unwrap();
    assert!(matches!(
        run_async(ks.get("a/0")),
        Err(VirtualStoreError::ChunkTooLarge { cap: 32, .. })
    ));
}

#[test]
fn kerchunk_lists_directories_and_synthesizes_consolidated_metadata() {
    let manifest = br#"{"version":1,"refs":{
        ".zgroup":"{\"zarr_format\":2}",
        "g/.zgroup":{"zarr_format":2},
        "g/v/.zarray":"{\"zarr_format\":2,\"shape\":[1],\"chunks\":[1],\"dtype\":\"|u1\",\"compressor\":null}",
        "g/v/0":"base64:AQ=="}}"#;
    let ks = KerchunkStore::from_json_bytes(MemoryStore::new(), "refs.json", manifest).unwrap();
    assert_eq!(ks.ref_count(), 4);
    assert_eq!(ks.version(), ZarrVersion::V2);
    assert_eq!(
        run_async(ks.list_dir("")).unwrap().unwrap(),
        vec![".zgroup", "g"]
    );
    assert_eq!(
        run_async(ks.list_dir("g")).unwrap().unwrap(),
        vec![".zgroup", "v"]
    );
    let consolidated = run_async(ks.get(".zmetadata")).unwrap().unwrap();
    let h = ZarrHierarchy::open_v2_consolidated_from_bytes(&consolidated).unwrap();
    assert_eq!(h.array("g/v").unwrap().shape, vec![1]);
    assert_eq!(run_async(ks.get("g/v/0")).unwrap().unwrap(), vec![1]);
}

#[test]
fn kerchunk_rejects_malformed_references() {
    let cases: [&[u8]; 6] = [
        br#"{"refs":{}}"#,
        br#"{"version":1}"#,
        br#"{"version":1,"refs":{"a":["u",1]}}"#,
        br#"{"version":1,"refs":{"a":["u",-1,2]}}"#,
        br#"{"version":1,"refs":{"a":"base64:!!!"}}"#,
        br#"{"version":1,"refs":{"a":["{{unclosed",0,1]}}"#,
    ];
    for bytes in cases {
        assert!(
            KerchunkStore::from_json_bytes(MemoryStore::new(), "m.json", bytes).is_err(),
            "{}",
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
    assert!(resolve_target_uri("m.json", "  ").is_err());
    assert!(is_kerchunk_json_path("https://h/refs.json?sig=1"));
    assert!(!is_kerchunk_json_path("https://h/a/zarr.json"));
    assert!(!is_kerchunk_json_path("https://h/a.zarr"));
}
