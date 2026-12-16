//! Automated allocation-count and zero-copy verification for `zarr-virtual` hot paths.
//!
//! Uses `stats_alloc` to prove that static RPITIT dispatch across `MemoryStore`, `VirtualStore`,
//! `KerchunkStore`, `IcechunkStore`, and `EndpointPolicy` performs **zero heap allocations**
//! (zero future-boxing and zero payload-copy / key-normalization / URI-authorization allocations)
//! on hot `get`, `get_range`, and `resolve` paths.

#![cfg(not(target_arch = "wasm32"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::future::{self, Future};
use std::hint::black_box;
use std::sync::Arc;

use futures_executor::block_on;
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};
use zarr_virtual::{
    ByteRange, Bytes, ChunkLocation, ChunkResolver, DynChunkResolver, DynStore, EndpointPolicy,
    Error, GetOptions, GetRange, MaybeSend, MemoryStore, Origin, ReadLimits, RemoteTargets, Store,
    Unresolved, UrlPrefix, VirtualStore,
};

#[global_allocator]
static GLOBAL: &StatsAlloc<std::alloc::System> = &INSTRUMENTED_SYSTEM;

fn assert_zero_allocs(label: &str, mut f: impl FnMut()) {
    // Warm up any one-time thread-local state (e.g. `futures_executor` thread-local waker).
    f();
    let reg = Region::new(GLOBAL);
    f();
    let stats = reg.change();
    assert_eq!(
        stats.allocations, 0,
        "{label}: expected 0 heap allocations, got {} ({} bytes)",
        stats.allocations, stats.bytes_allocated
    );
    assert_eq!(
        stats.bytes_allocated, 0,
        "{label}: expected 0 bytes allocated, got {}",
        stats.bytes_allocated
    );
}

fn assert_send<T: Send>(val: T) -> T {
    val
}

/// Single test entrypoint so no sibling test threads can allocate into the process-wide
/// `#[global_allocator]` during `Region::new(GLOBAL)` measurements.
#[test]
fn hot_paths_are_zero_alloc_and_zero_copy() {
    check_memory_store();
    check_virtual_store();
    #[cfg(feature = "kerchunk")]
    check_kerchunk_store();
    #[cfg(all(feature = "icechunk", feature = "__fixtures"))]
    {
        check_icechunk_store();
        check_icechunk_metadata_allocation();
    }
    check_dyn_store_and_dyn_resolver();
}

fn check_memory_store() {
    let backing_bytes = Bytes::from(vec![0x5Au8; 16 * 1024]);
    let base_ptr = backing_bytes.as_ptr();

    let mut mem = MemoryStore::new();
    mem.insert("data/granule.bin", backing_bytes.clone());
    mem.insert("https://data.example.com/granule.bin", backing_bytes);

    let default_opts = GetOptions::default();
    let range_opts =
        GetOptions::default().with_range(GetRange::Bounded(ByteRange::new(1024, 4096).unwrap()));
    let suffix_opts = GetOptions::default().with_range(GetRange::Suffix(512));

    // Verify exact pointer identity (zero payload copy).
    let got = block_on(assert_send(mem.get("/data/granule.bin/", range_opts)))
        .unwrap()
        .unwrap();
    assert_eq!(got.bytes.len(), 4096);
    assert_eq!(got.bytes.as_ptr(), base_ptr.wrapping_add(1024));

    assert_zero_allocs("MemoryStore::get whole", || {
        let r = block_on(mem.get("data/granule.bin", default_opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("MemoryStore::get bounded range", || {
        let r = block_on(mem.get("/data/granule.bin/", range_opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("MemoryStore::get suffix", || {
        let r = block_on(mem.get("data/granule.bin", suffix_opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("MemoryStore::get missing", || {
        let r = block_on(mem.get("does/not/exist", default_opts)).unwrap();
        black_box(r);
    });

    let policy = EndpointPolicy::default();
    let auth = policy
        .authorize(Origin::Remote, "https://data.example.com/granule.bin")
        .unwrap();
    assert_zero_allocs("MemoryStore::get_external bounded range", || {
        let r = block_on(mem.get_external(&auth, range_opts)).unwrap();
        black_box(r);
    });

    // Blanket forwarding impls (&S, Box<S>, Arc<S>) must also be zero-alloc.
    let mem_ref: &MemoryStore = &mem;
    let mem_box: Box<MemoryStore> = Box::new(mem.clone());
    let mem_arc: Arc<MemoryStore> = Arc::new(mem.clone());
    assert_zero_allocs("&MemoryStore::get", || {
        let r = block_on(mem_ref.get("data/granule.bin", range_opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("Box<MemoryStore>::get", || {
        let r = block_on(mem_box.get("data/granule.bin", range_opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("Arc<MemoryStore>::get", || {
        let r = block_on(mem_arc.get("data/granule.bin", range_opts)).unwrap();
        black_box(r);
    });
}

struct StaticResolver {
    inline: Bytes,
    store_key: Arc<str>,
    https_uri: Arc<str>,
    s3_uri: Arc<str>,
}

impl ChunkResolver for StaticResolver {
    fn resolve<'a>(
        &'a self,
        key: &'a str,
    ) -> impl Future<Output = Result<Option<ChunkLocation>, Error>> + MaybeSend {
        let loc = match key {
            "inline" => Some(ChunkLocation::Inline(self.inline.clone())),
            "store_slice" => Some(ChunkLocation::Store {
                key: Arc::clone(&self.store_key),
                range: Some(ByteRange::new(1024, 4096).unwrap()),
            }),
            "https_slice" => Some(ChunkLocation::External {
                uri: Arc::clone(&self.https_uri),
                range: Some(ByteRange::new(1024, 4096).unwrap()),
            }),
            "s3_slice" => Some(ChunkLocation::External {
                uri: Arc::clone(&self.s3_uri),
                range: Some(ByteRange::new(1024, 4096).unwrap()),
            }),
            _ => None,
        };
        future::ready(Ok(loc))
    }
}

fn check_virtual_store() {
    let backing_bytes = Bytes::from(vec![0xCDu8; 16 * 1024]);
    let base_ptr = backing_bytes.as_ptr();
    let inline_bytes = Bytes::from_static(b"inline-payload-bytes");

    let mut mem = MemoryStore::new();
    mem.insert("blob", backing_bytes.clone());
    mem.insert("zarr.json", backing_bytes.clone());
    mem.insert(
        "https://data.example.com/granule.bin",
        backing_bytes.clone(),
    );
    mem.insert("s3://bucket/granule.bin", backing_bytes);

    let resolver = StaticResolver {
        inline: inline_bytes.clone(),
        store_key: Arc::from("blob"),
        https_uri: Arc::from("https://data.example.com/granule.bin"),
        s3_uri: Arc::from("s3://bucket/granule.bin"),
    };

    let vs_https = VirtualStore::new(
        mem.clone(),
        resolver,
        Unresolved::PassThrough,
        EndpointPolicy::default().remote_targets(RemoteTargets::PublicOnly),
        ReadLimits::default(),
    );

    let default_opts = GetOptions::default();

    // Pointer identity checks (zero payload copy).
    let got_inline = block_on(assert_send(vs_https.get("inline", default_opts)))
        .unwrap()
        .unwrap();
    assert_eq!(got_inline.bytes.as_ptr(), inline_bytes.as_ptr());

    let got_https = block_on(assert_send(vs_https.get("https_slice", default_opts)))
        .unwrap()
        .unwrap();
    assert_eq!(got_https.bytes.as_ptr(), base_ptr.wrapping_add(1024));

    assert_zero_allocs("VirtualStore::resolve inline", || {
        let r = block_on(vs_https.resolve("inline")).unwrap();
        black_box(r);
    });
    assert_zero_allocs("VirtualStore::get inline", || {
        let r = block_on(vs_https.get("inline", default_opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("VirtualStore::get store slice", || {
        let r = block_on(vs_https.get("store_slice", default_opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("VirtualStore::get external https PublicOnly", || {
        let r = block_on(vs_https.get("https_slice", default_opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("VirtualStore::get PassThrough", || {
        let r = block_on(vs_https.get("zarr.json", default_opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("VirtualStore::get PassThrough missing", || {
        let r = block_on(vs_https.get("missing", default_opts)).unwrap();
        black_box(r);
    });

    // S3 prefix allowlist check must also be zero-alloc.
    let vs_s3 = VirtualStore::new(
        mem,
        StaticResolver {
            inline: inline_bytes,
            store_key: Arc::from("blob"),
            https_uri: Arc::from("https://data.example.com/granule.bin"),
            s3_uri: Arc::from("s3://bucket/granule.bin"),
        },
        Unresolved::Missing,
        EndpointPolicy::default().remote_targets(RemoteTargets::Prefixes(vec![
            UrlPrefix::new("s3://bucket/").unwrap(),
        ])),
        ReadLimits::default(),
    );
    assert_zero_allocs("VirtualStore::get external s3 Prefixes", || {
        let r = block_on(vs_s3.get("s3_slice", default_opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("VirtualStore::get Missing hole", || {
        let r = block_on(vs_s3.get("unknown", default_opts)).unwrap();
        black_box(r);
    });
}

#[cfg(feature = "kerchunk")]
fn check_kerchunk_store() {
    use zarr_virtual::{KerchunkStore, LocalTargets};

    let backing_bytes = Bytes::from(vec![0xEFu8; 16 * 1024]);
    let base_ptr = backing_bytes.as_ptr();

    let mut mem = MemoryStore::new();
    mem.insert("data/granule.bin", backing_bytes.clone());
    mem.insert(
        "https://data.example.com/granule.bin",
        backing_bytes.clone(),
    );
    mem.insert("s3://bucket/granule.bin", backing_bytes);

    let manifest = serde_json::json!({
        "version": 1,
        "refs": {
            ".zgroup":{"zarr_format":2},
            "a/.zarray":{"zarr_format":2,"shape":[6],"chunks":[2],"dtype":"|u1","compressor":null,"filters":null,"order":"C","fill_value":0},
            "a/0":"base64:AQID",
            "a/1":["s3://bucket/granule.bin",1024,4096],
            "a/inline": "base64:AQIDBAUGBwg=",
            "a/local": ["data/granule.bin", 1024, 4096],
            "a/https": ["https://data.example.com/granule.bin", 1024, 4096],
            "a/s3": ["s3://bucket/granule.bin", 1024, 4096],
        }
    });
    let manifest_bytes = serde_json::to_vec(&manifest).unwrap();

    let kc_pub = KerchunkStore::builder(mem.clone())
        .manifest_uri("manifest.json")
        .endpoints(
            EndpointPolicy::default()
                .local_targets(LocalTargets::AnyPath)
                .remote_targets(RemoteTargets::PublicOnly),
        )
        .parse(&manifest_bytes)
        .unwrap();

    let kc_s3 = KerchunkStore::builder(mem)
        .manifest_uri("manifest.json")
        .endpoints(
            EndpointPolicy::default().remote_targets(RemoteTargets::Prefixes(vec![
                UrlPrefix::new("s3://bucket/").unwrap(),
            ])),
        )
        .parse(&manifest_bytes)
        .unwrap();

    let opts = GetOptions::default();

    // Pointer identity check (zero payload copy).
    let got = block_on(assert_send(kc_s3.get("a/s3", opts)))
        .unwrap()
        .unwrap();
    assert_eq!(got.bytes.as_ptr(), base_ptr.wrapping_add(1024));

    let hierarchy = block_on(kc_s3.open_hierarchy()).unwrap();
    let index = kc_s3
        .coordinate_index(hierarchy.array_ref("a").unwrap())
        .unwrap();
    let mut out = Vec::with_capacity(4);
    assert_zero_allocs("KerchunkIndex::resolve_coords_batch", || {
        index
            .resolve_coords_batch(black_box(&[[0], [1], [2], [1]]), &mut out)
            .unwrap();
        black_box(&out);
    });
    assert_zero_allocs("KerchunkStore::resolve external", || {
        let r = block_on(kc_s3.resolve("a/s3")).unwrap();
        black_box(r);
    });
    assert_zero_allocs("KerchunkStore::get inline", || {
        let r = block_on(kc_pub.get("a/inline", opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("KerchunkStore::get local range", || {
        let r = block_on(kc_pub.get("a/local", opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("KerchunkStore::get https PublicOnly range", || {
        let r = block_on(kc_pub.get("a/https", opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("KerchunkStore::get s3 Prefixes range", || {
        let r = block_on(kc_s3.get("a/s3", opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("KerchunkStore::get hole", || {
        let r = block_on(kc_s3.get("a/missing", opts)).unwrap();
        black_box(r);
    });
}

#[cfg(all(feature = "icechunk", feature = "__fixtures"))]
fn check_icechunk_metadata_allocation() {
    use zarr_virtual::ErrorKind;
    use zarr_virtual::fixture::{MANIFEST_FILE_TYPE, unwrap_icechunk_file, wrap_icechunk_binary};

    // An empty raw block with a forged 32 MiB content size. Neither a single segment
    // nor a small explicit window should cause allocation of the full allowed output.
    let cap = 32 * 1024 * 1024u32;
    for descriptor in [0xa0, 0x80] {
        let mut raw = wrap_icechunk_binary(MANIFEST_FILE_TYPE, false, &[]);
        *raw.last_mut().unwrap() = 1; // Zstd compression
        raw.extend_from_slice(&[0x28, 0xb5, 0x2f, 0xfd, descriptor]);
        if descriptor == 0x80 {
            raw.push(0x08);
        }
        raw.extend_from_slice(&cap.to_le_bytes());
        raw.extend_from_slice(&[1, 0, 0]);
        let region = Region::new(GLOBAL);
        let err = unwrap_icechunk_file(&raw, MANIFEST_FILE_TYPE, cap as usize).unwrap_err();
        let stats = region.change();
        assert_eq!(err.kind(), ErrorKind::InvalidMetadata);
        assert!(stats.bytes_allocated < 1024 * 1024, "{stats:?}");
    }
}

#[cfg(all(feature = "icechunk", feature = "__fixtures"))]
fn check_icechunk_store() {
    use zarr_virtual::fixture::{
        IcechunkArraySpec, IcechunkTestChunk, build_icechunk_manifest, build_icechunk_snapshot,
        encode_crockford,
    };
    use zarr_virtual::{IcechunkRef, IcechunkStore};

    let backing_bytes = Bytes::from(vec![0x77u8; 16 * 1024]);
    let base_ptr = backing_bytes.as_ptr();

    let snap_id = [1u8; 12];
    let man_id = [2u8; 12];
    let chunk_id = [3u8; 12];
    let array_user_data = br#"{"zarr_format":3,"node_type":"array","shape":[16],"data_type":"uint8","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4]}},"chunk_key_encoding":{"name":"default"},"fill_value":0,"codecs":[{"name":"bytes"}]}"#;
    let snap_bytes = build_icechunk_snapshot(
        snap_id,
        b"{}",
        &[IcechunkArraySpec {
            node_id: [1; 8],
            path: "/temp".to_string(),
            zarr_json: array_user_data.to_vec(),
            shape: vec![(16, 4)],
            dim_names: vec!["x".to_string()],
            manifests: vec![(man_id, vec![(0, 4)])],
        }],
    );
    let man_bytes = build_icechunk_manifest(
        man_id,
        &[(
            [1; 8],
            &[
                IcechunkTestChunk::Inline(vec![0], b"inline-bytes".to_vec()),
                IcechunkTestChunk::Native(vec![1], chunk_id, 1024, 4096),
                IcechunkTestChunk::Virtual(
                    vec![2],
                    "s3://bucket/granule.bin".to_string(),
                    1024,
                    4096,
                ),
            ],
        )],
    );
    let snap_s = encode_crockford(&snap_id);
    let man_s = encode_crockford(&man_id);
    let chunk_s = encode_crockford(&chunk_id);

    let mut mem = MemoryStore::new();
    mem.insert(
        "refs/branch.main/ref.json",
        format!(r#"{{"snapshot":"{snap_s}"}}"#).into_bytes(),
    );
    mem.insert(format!("snapshots/{snap_s}"), snap_bytes);
    mem.insert(format!("manifests/{man_s}"), man_bytes);
    mem.insert(format!("chunks/{chunk_s}"), backing_bytes.clone());
    mem.insert("s3://bucket/granule.bin", backing_bytes);
    mem.insert(
        "config.yaml",
        b"virtual_chunk_containers:\n  - url_prefix: s3://bucket/\n".to_vec(),
    );

    let ic = block_on(
        IcechunkStore::builder(mem)
            .version(IcechunkRef::main())
            .endpoints(
                EndpointPolicy::default().remote_targets(RemoteTargets::Prefixes(vec![
                    UrlPrefix::new("s3://bucket/").unwrap(),
                ])),
            )
            .open(),
    )
    .unwrap();

    let opts = GetOptions::default();
    // Warm manifest cache once.
    let _ = block_on(assert_send(ic.get("temp/c/0", opts))).unwrap();

    let mut out = Vec::with_capacity(5);
    assert_zero_allocs("IcechunkStore::resolve_coords_batch", || {
        block_on(assert_send(ic.resolve_coords_batch(
            "temp",
            black_box(&[[0], [1], [2], [3], [1]]),
            &mut out,
        )))
        .unwrap();
        black_box(&out);
    });

    // Pointer identity checks (zero payload copy).
    let got_native = block_on(assert_send(ic.get("temp/c/1", opts)))
        .unwrap()
        .unwrap();
    assert_eq!(got_native.bytes.as_ptr(), base_ptr.wrapping_add(1024));
    let got_virtual = block_on(assert_send(ic.get("temp/c/2", opts)))
        .unwrap()
        .unwrap();
    assert_eq!(got_virtual.bytes.as_ptr(), base_ptr.wrapping_add(1024));

    assert_zero_allocs("IcechunkStore::resolve native", || {
        let r = block_on(ChunkResolver::resolve(&ic, "temp/c/1")).unwrap();
        black_box(r);
    });
    assert_zero_allocs("IcechunkStore::get zarr.json", || {
        let r = block_on(ic.get("temp/zarr.json", opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("IcechunkStore::get inline", || {
        let r = block_on(ic.get("temp/c/0", opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("IcechunkStore::get native range", || {
        let r = block_on(ic.get("temp/c/1", opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("IcechunkStore::get virtual s3 range", || {
        let r = block_on(ic.get("temp/c/2", opts)).unwrap();
        black_box(r);
    });
    assert_zero_allocs("IcechunkStore::get hole", || {
        let r = block_on(ic.get("temp/c/3", opts)).unwrap();
        black_box(r);
    });
}

fn check_dyn_store_and_dyn_resolver() {
    let mut mem = MemoryStore::new();
    mem.insert("k", b"hello".to_vec());

    let resolver = DynChunkResolver::new(StaticResolver {
        inline: Bytes::from_static(b"world"),
        store_key: Arc::from("k"),
        https_uri: Arc::from("https://data.example.com/a"),
        s3_uri: Arc::from("s3://bucket/a"),
    });
    let vs = VirtualStore::new(
        DynStore::new(mem.clone()),
        resolver,
        Unresolved::PassThrough,
        EndpointPolicy::default(),
        ReadLimits::default(),
    );

    let stores: Vec<DynStore> = vec![DynStore::new(mem), DynStore::new(vs)];
    let a = block_on(assert_send(stores[0].get("k", GetOptions::default())))
        .unwrap()
        .unwrap();
    let b = block_on(assert_send(stores[1].get("inline", GetOptions::default())))
        .unwrap()
        .unwrap();
    let c = block_on(assert_send(stores[1].get("k", GetOptions::default())))
        .unwrap()
        .unwrap();
    assert_eq!(&a.bytes[..], b"hello");
    assert_eq!(&b.bytes[..], b"world");
    assert_eq!(&c.bytes[..], b"hello");
}
