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

All limits live on `VirtualStoreConfig` (no hidden environment variables): `max_manifest_bytes` (32 MiB), `max_kerchunk_manifest_bytes` (128 MiB), `max_chunk_bytes` (128 MiB, applied to inline, byte-range and whole-object reads alike), `max_cached_manifests` (256), `max_kerchunk_target_uri_bytes` (64 KiB) and `max_kerchunk_expanded_bytes` (512 MiB) for template expansion, plus the endpoint policy below.

Every external target goes through `zarr_virtual::policy::authorize_endpoint` before any backend read:

- Remote-origin stores (a remote backend, or a Kerchunk manifest loaded from a remote URI) refuse local targets (`file://`, bare and relative paths, unknown schemes).
- `allowed_url_prefixes` restricts targets to prefixes matched at clean boundaries; a match is an explicit authorization.
- Without an allowlist match, loopback / private / link-local / CGNAT / metadata hosts are refused (`deny_private_network_targets`, on by default).
- Local targets reject `..` and encoded traversal and can be confined with `local_target_roots`.

The crate does no I/O, so network adapters must still check *resolved* addresses (`policy::is_private_network_addr`), authorize each redirect hop (`policy::authorize_redirect`) or disable redirects, and should override `ZarrStore::get_bounded` to stop oversized transfers early.

## Cargo features

| Feature | Default | Enables |
|---|---|---|
| `kerchunk` | yes | `KerchunkStore` (pulls in `base64`) |
| `icechunk` | yes | `IcechunkStore` (pulls in `ruzstd`) |

With `default-features = false` you keep the `ZarrStore` / `VirtualChunkResolver` traits, `VirtualZarrStore`, `fetch_chunk_payloads`, hierarchy and metadata parsing. `serde_json` is a public dependency (`serde_json::Value` appears in hierarchy/metadata types) and follows its 1.x semver.

MSRV: Rust 1.88.

## What this is not

- **Read-only.** If you need commits, transactions, or writes, use the official `icechunk` crate.
- **No chunk codecs or sharding.** This resolves and fetches raw chunk bytes and array metadata JSON; decode them with `zarrs`, `blosc-decode`, etc.
- **Hand-written FlatBuffer parser.** Icechunk is still evolving; compressed location dictionaries and non-regular chunk grids currently return `VirtualStoreError::Unsupported`.

## License

[MIT](LICENSE)
