# zarr-virtual

Pure-Rust, sans-IO, WASM-ready **read-only** virtual Zarr stores:

- **Icechunk v1 and v2** — hand-written, bounds-checked FlatBuffer parser for `Snapshot`,
  `Manifest`, and `Repo` files; branch / tag / snapshot refs; lazy manifest loading with extent
  pruning; inline, native (`chunks/<id>`), and virtual chunks.
- **Kerchunk v1** reference JSON — templates, `base64:` inline data, `[uri]` / `[uri, offset, length]`
  references, and relative URIs resolved against the manifest location.

No `tokio`, no `object_store`, no AWS SDK, no Arrow, no `unsafe` (`#![forbid(unsafe_code)]`).
The crate never performs I/O: you implement the small async `ZarrStore` trait over `fetch`,
`reqwest`, an object-store client, or the filesystem, and `zarr-virtual` tells you where each
chunk's bytes live and fetches them through your store. It checks for `wasm32-unknown-unknown`.

Dependencies: `serde_json`, `base64`, `thiserror`, `futures-util` (no default features), and the
pure-Rust `ruzstd` decoder for compressed Icechunk metadata.

## Quickstart (Kerchunk)

```rust
use zarr_virtual::{KerchunkStore, MemoryStore, ZarrStore};

# futures_executor::block_on(async {
// Stand-in for your transport: any type implementing `ZarrStore`.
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
assert_eq!(store.get("temp/0.0").await?, Some(vec![1, 2]));   // byte range
assert_eq!(store.get("temp/1.0").await?, Some(vec![9, 10]));  // inline base64
assert_eq!(store.get("temp/9.9").await?, None);               // hole -> use the fill value
# Ok::<(), Box<dyn std::error::Error>>(())
# }).unwrap();
```

## Icechunk

```rust,no_run
use std::sync::Arc;
use zarr_virtual::{IcechunkRef, IcechunkStore, VirtualStoreConfig, ZarrStore};

async fn read(backing: Arc<dyn ZarrStore>) -> Result<(), zarr_virtual::VirtualStoreError> {
    // `backing` addresses the repository root (`refs/`, `snapshots/`, `manifests/`, `chunks/`).
    let config = VirtualStoreConfig::default().with_allowed_url_prefixes(["s3://my-bucket/"]);
    let repo = IcechunkStore::open_with_config(
        backing,
        &IcechunkRef::from_parts(None, Some("main"), None)?, // or snapshot / tag
        config,
    )
    .await?;

    let hierarchy = repo.hierarchy();                 // arrays + groups from the snapshot
    let meta = repo.get("temp/zarr.json").await?;     // synthesized Zarr v3 array metadata
    let chunk = repo.get("temp/c/0/0").await?;        // inline / native / virtual, resolved for you
    # let _ = (hierarchy, meta, chunk);
    Ok(())
}
```

`IcechunkStore` is itself a `ZarrStore`, so you can hand it to any Zarr reader that speaks that
trait, or use `fetch_chunk_payloads` to fetch many chunk keys with per-URI range coalescing.

## Configuration and security

Manifests are untrusted input. Everything that used to be a process-wide environment variable is
an explicit field on `VirtualStoreConfig`:

| Field | Default | Purpose |
|---|---|---|
| `max_manifest_bytes` | 32 MiB | Cap on one decompressed Icechunk snapshot / manifest / repo file |
| `max_kerchunk_manifest_bytes` | 128 MiB | Cap on a Kerchunk JSON manifest |
| `max_chunk_bytes` | 128 MiB | Cap on one virtual chunk range or whole-object fetch |
| `max_cached_manifests` | 256 | Parsed Icechunk manifests kept in memory (FIFO) |
| `allowed_url_prefixes` | `None` | Optional allowlist for external URIs, matched at clean boundaries |

Additionally: stores whose `is_remote_store()` is `true` refuse manifest targets that resolve to
local paths (`file://`, `/etc/passwd`, relative paths), allowlist matching rejects `..`,
backslashes, and (double-)percent-encoded traversal, and an Icechunk repository's own
`virtual_chunk_containers` (from `config.yaml`) are enforced as well.

## Scope

Read-only. Icechunk compressed virtual-chunk location dictionaries and non-regular (rectilinear)
chunk grids are reported as `VirtualStoreError::Unsupported` rather than mis-read. Chunk *decoding*
(codecs, sharding, dtype handling) is out of scope: this crate resolves and fetches raw chunk
bytes and exposes array metadata (`ArrayMeta`) as parsed JSON.

## Development

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
RUST_MIN_STACK=8388608 cargo test
cargo test --doc
cargo check --target wasm32-unknown-unknown
```

## License

MIT — see [LICENSE](LICENSE).
