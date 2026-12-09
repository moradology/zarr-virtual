# `zarr-virtual`

**Read-only, sans-IO Icechunk v1/v2 and Kerchunk v1 virtual Zarr store resolver in pure Rust.** No `tokio`, no `object_store`, no AWS SDK, no Arrow, and `#![forbid(unsafe_code)]`. Builds for `wasm32-unknown-unknown`. Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Not yet published to crates.io.

## Why it exists

The official `icechunk` crate is a full transactional read/write engine that pulls in `object_store` and cloud SDK stacks. If you only need to *read* Icechunk snapshots/manifests or Kerchunk reference JSON in a browser, edge worker, or custom HTTP client, `zarr-virtual` lets you implement one small async `ZarrStore` trait and resolves chunk keys to byte ranges without dragging in a storage stack.

Dependencies: `serde_json`, `base64`, `thiserror`, `futures-util`, and `ruzstd` (for zstd-compressed Icechunk metadata).

## Example (Kerchunk)

```rust
use zarr_virtual::{KerchunkStore, MemoryStore, ZarrStore};

# futures_executor::block_on(async {
let mut backing = MemoryStore::new();
backing.insert("data/granule.bin", vec![1u8, 2, 3, 4, 5, 6, 7, 8]);

let manifest = serde_json::json!({
    "version": 1,
    "templates": { "d": "data" },
    "refs": {
        ".zgroup": "{\"zarr_format\":2}",
        "temp/.zarray": "{\"zarr_format\":2,\"shape\":[2,2],\"chunks\":[1,2],\"dtype\":\"|u1\",\"compressor\":null,\"fill_value\":0}",
        "temp/0.0": ["{{d}}/granule.bin", 0, 2],
        "temp/1.0": "base64:CQo="
    }
});
let store = KerchunkStore::from_json_bytes(backing, "manifest.json", &serde_json::to_vec(&manifest)?)?;

let hierarchy = store.open_hierarchy().await?;
assert_eq!(hierarchy.array("temp").unwrap().shape, vec![2, 2]);
assert_eq!(store.get("temp/0.0").await?, Some(vec![1, 2]));
assert_eq!(store.get("temp/1.0").await?, Some(vec![9, 10]));
assert_eq!(store.get("temp/9.9").await?, None);
# Ok::<(), Box<dyn std::error::Error>>(())
# }).unwrap();
```

`IcechunkStore::open_with_config` exposes the same `ZarrStore` interface for Icechunk v1/v2 repositories (branches, tags, snapshots, lazy extent-pruned manifests, and `config.yaml` `virtual_chunk_containers`).

## Untrusted manifests & safety caps

All limits live on `VirtualStoreConfig` (no hidden environment variables): `max_manifest_bytes` (32 MiB), `max_kerchunk_manifest_bytes` (128 MiB), `max_chunk_bytes` (128 MiB), `max_cached_manifests` (256), and `allowed_url_prefixes`. Remote stores refuse local path targets (`file://`, relative paths, traversal) by default.

## What this is not

- **Read-only.** If you need commits, transactions, or writes, use the official `icechunk` crate.
- **No chunk codecs or sharding.** This resolves and fetches raw chunk bytes and array metadata JSON; decode them with `zarrs`, `blosc-decode`, etc.
- **Hand-written FlatBuffer parser.** Icechunk is still evolving; compressed location dictionaries and non-regular chunk grids currently return `VirtualStoreError::Unsupported`.

## License

[MIT](LICENSE)
