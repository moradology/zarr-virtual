//! Reproducible release-mode allocation & throughput benchmark for `zarr-virtual` hot paths.
//!
//! Run with:
//! ```text
//! cargo run --release --example bench_hot_paths --features __fixtures
//! ```

use std::hint::black_box;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

use futures_executor::block_on;
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};
use zarr_virtual::fixture::{
    IcechunkArraySpec, IcechunkTestChunk, build_icechunk_manifest, build_icechunk_snapshot,
    encode_crockford,
};
use zarr_virtual::{
    ByteRange, EndpointPolicy, GetOptions, GetRange, IcechunkRef, IcechunkStore, KerchunkStore,
    LocalTargets, MemoryStore, RemoteTargets, Store, UrlPrefix,
};

#[global_allocator]
static GLOBAL: &StatsAlloc<std::alloc::System> = &INSTRUMENTED_SYSTEM;

fn measure_allocs(name: &str, f: impl FnMut()) -> usize {
    let mut f = f;
    // Warm up once before measuring.
    f();
    let reg = Region::new(GLOBAL);
    f();
    let stats = reg.change();
    println!(
        "{name:<42} allocs={:<4} bytes_alloc={:<6}",
        stats.allocations, stats.bytes_allocated
    );
    stats.allocations
}

fn bench_throughput(name: &str, iters: usize, mut f: impl FnMut()) {
    // Warmup
    for _ in 0..(iters / 10).max(100) {
        f();
    }
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let elapsed = start.elapsed();
    let ns_per_op = elapsed.as_nanos() as f64 / iters as f64;
    let ops_per_sec = iters as f64 / elapsed.as_secs_f64();
    println!(
        "{name:<42} {:>8.1} ns/op  ({:>10.0} ops/s, {} iters in {:.1}ms)",
        ns_per_op,
        ops_per_sec,
        iters,
        elapsed.as_secs_f64() * 1000.0
    );
}

fn main() {
    let payload = vec![0xABu8; 64 * 1024];

    // 1. MemoryStore setup
    let mut mem = MemoryStore::new();
    mem.insert("data/granule.bin", payload.clone());
    mem.insert("https://data.example.com/granule.bin", payload.clone());
    mem.insert("s3://bucket/granule.bin", payload.clone());

    // 2. KerchunkStore setup (inline, local byte-range, public HTTPS byte-range, S3 prefix byte-range)
    let manifest_json = serde_json::json!({
        "version": 1,
        "refs": {
            ".zgroup": "{\"zarr_format\":2}",
            "a/inline": "base64:AQIDBAUGBwg=",
            "a/local": ["data/granule.bin", 1024, 4096],
            "a/https": ["https://data.example.com/granule.bin", 1024, 4096],
            "a/s3": ["s3://bucket/granule.bin", 1024, 4096],
        }
    });
    let kc_https = KerchunkStore::builder(mem.clone())
        .manifest_uri("manifest.json")
        .endpoints(
            EndpointPolicy::default()
                .local_targets(LocalTargets::AnyPath)
                .remote_targets(RemoteTargets::PublicOnly),
        )
        .parse(&serde_json::to_vec(&manifest_json).unwrap())
        .unwrap();

    let kc_s3 = KerchunkStore::builder(mem.clone())
        .manifest_uri("manifest.json")
        .endpoints(
            EndpointPolicy::default().remote_targets(RemoteTargets::Prefixes(vec![
                UrlPrefix::new("s3://bucket/").unwrap(),
            ])),
        )
        .parse(&serde_json::to_vec(&manifest_json).unwrap())
        .unwrap();

    // 3. IcechunkStore setup (inline, native, virtual)
    let mut ic_mem = MemoryStore::new();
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
    ic_mem.insert(
        "refs/branch.main/ref.json",
        format!(r#"{{"snapshot":"{snap_s}"}}"#).into_bytes(),
    );
    ic_mem.insert(format!("snapshots/{snap_s}"), snap_bytes);
    ic_mem.insert(format!("manifests/{man_s}"), man_bytes);
    ic_mem.insert(format!("chunks/{chunk_s}"), payload.clone());
    ic_mem.insert("s3://bucket/granule.bin", payload);
    ic_mem.insert(
        "config.yaml",
        b"virtual_chunk_containers:\n  - url_prefix: s3://bucket/\n".to_vec(),
    );

    let ic_store = block_on(
        IcechunkStore::builder(Arc::new(ic_mem))
            .version(IcechunkRef::main())
            .endpoints(
                EndpointPolicy::default().remote_targets(RemoteTargets::Prefixes(vec![
                    UrlPrefix::new("s3://bucket/").unwrap(),
                ])),
            )
            .open(),
    )
    .unwrap();

    // Warm manifest cache in IcechunkStore
    let _ = block_on(ic_store.get("temp/c/0", GetOptions::default())).unwrap();

    let range_opts =
        GetOptions::default().with_range(GetRange::Bounded(ByteRange::new(1024, 4096).unwrap()));
    let default_opts = GetOptions::default();

    println!("=== ALLOCATIONS PER SINGLE OP ===");
    measure_allocs("MemoryStore::get (whole)", || {
        let r = block_on(mem.get("data/granule.bin", default_opts)).unwrap();
        black_box(r);
    });
    measure_allocs("MemoryStore::get (bounded range)", || {
        let r = block_on(mem.get("data/granule.bin", range_opts)).unwrap();
        black_box(r);
    });
    measure_allocs("KerchunkStore::get (inline)", || {
        let r = block_on(kc_https.get("a/inline", default_opts)).unwrap();
        black_box(r);
    });
    measure_allocs("KerchunkStore::get (local range)", || {
        let r = block_on(kc_https.get("a/local", default_opts)).unwrap();
        black_box(r);
    });
    measure_allocs("KerchunkStore::get (https PublicOnly)", || {
        let r = block_on(kc_https.get("a/https", default_opts)).unwrap();
        black_box(r);
    });
    measure_allocs("KerchunkStore::get (s3 Prefixes)", || {
        let r = block_on(kc_s3.get("a/s3", default_opts)).unwrap();
        black_box(r);
    });
    measure_allocs("IcechunkStore::get (inline)", || {
        let r = block_on(ic_store.get("temp/c/0", default_opts)).unwrap();
        black_box(r);
    });
    measure_allocs("IcechunkStore::get (native range)", || {
        let r = block_on(ic_store.get("temp/c/1", default_opts)).unwrap();
        black_box(r);
    });
    measure_allocs("IcechunkStore::get (virtual s3 range)", || {
        let r = block_on(ic_store.get("temp/c/2", default_opts)).unwrap();
        black_box(r);
    });

    let batch_keys: Vec<String> = (0..16).map(|_| "a/s3".to_string()).collect();
    let conc = NonZeroUsize::new(8).unwrap();
    measure_allocs("KerchunkStore::get_many (16x s3)", || {
        let r = block_on(kc_s3.get_many(&batch_keys, conc)).unwrap();
        black_box(r);
    });

    println!("\n=== RELEASE THROUGHPUT ===");
    let n = 200_000;
    bench_throughput("MemoryStore::get (bounded range)", n, || {
        let r = block_on(mem.get(black_box("data/granule.bin"), range_opts)).unwrap();
        black_box(r);
    });
    bench_throughput("KerchunkStore::get (inline)", n, || {
        let r = block_on(kc_https.get(black_box("a/inline"), default_opts)).unwrap();
        black_box(r);
    });
    bench_throughput("KerchunkStore::get (https PublicOnly)", n, || {
        let r = block_on(kc_https.get(black_box("a/https"), default_opts)).unwrap();
        black_box(r);
    });
    bench_throughput("KerchunkStore::get (s3 Prefixes)", n, || {
        let r = block_on(kc_s3.get(black_box("a/s3"), default_opts)).unwrap();
        black_box(r);
    });
    bench_throughput("IcechunkStore::get (inline)", n, || {
        let r = block_on(ic_store.get(black_box("temp/c/0"), default_opts)).unwrap();
        black_box(r);
    });
    bench_throughput("IcechunkStore::get (native range)", n, || {
        let r = block_on(ic_store.get(black_box("temp/c/1"), default_opts)).unwrap();
        black_box(r);
    });
    bench_throughput("IcechunkStore::get (virtual s3 range)", n, || {
        let r = block_on(ic_store.get(black_box("temp/c/2"), default_opts)).unwrap();
        black_box(r);
    });
    bench_throughput("KerchunkStore::get_many (16x s3)", 20_000, || {
        let r = block_on(kc_s3.get_many(black_box(&batch_keys), conc)).unwrap();
        black_box(r);
    });
}
