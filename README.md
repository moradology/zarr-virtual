# `zarr-virtual`

**Read-only, sans-IO Icechunk v1/v2 and Kerchunk v1 virtual Zarr store resolver in pure Rust.** No `tokio`, no `object_store`, no AWS SDK, no Arrow, and `#![forbid(unsafe_code)]`. Builds for `wasm32-unknown-unknown`. Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Not yet published to crates.io.

## Why it exists

The official `icechunk` crate is a full transactional read/write engine that pulls in `object_store` and cloud SDK stacks. If you only need to *read* Icechunk snapshots/manifests or Kerchunk reference JSON in a browser, edge worker, or custom HTTP client, `zarr-virtual` lets you implement one small async `Store` trait (two required methods: `get` and `origin`) and resolves chunk keys to byte ranges without dragging in a storage stack.

Dependencies: `serde_json`, `bytes`, `futures-util`, `base64` (Kerchunk), and `ruzstd` (zstd-compressed Icechunk metadata).

## Example (Kerchunk)

```rust
use zarr_virtual::{EndpointPolicy, GetOptions, KerchunkStore, LocalTargets, MemoryStore, Store};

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
let store = KerchunkStore::builder(backing)
    .manifest_uri("manifest.json")
    .endpoints(EndpointPolicy::default().local_targets(LocalTargets::AnyPath))
    .parse(&serde_json::to_vec(&manifest)?)?;

let hierarchy = store.open_hierarchy().await?;
assert_eq!(hierarchy.array("temp").unwrap().shape, vec![2, 2]);
let read = |key| store.get(key, GetOptions::default());
assert_eq!(&read("temp/0.0").await?.unwrap().bytes[..], &[1, 2]);
assert_eq!(&read("temp/1.0").await?.unwrap().bytes[..], &[9, 10]);
assert!(read("temp/9.9").await?.is_none()); // hole
# Ok::<(), Box<dyn std::error::Error>>(())
# }).unwrap();
```

## Example (Icechunk)

```rust,no_run
# #[cfg(feature = "icechunk")]
# async fn demo(backing: zarr_virtual::MemoryStore) -> Result<(), zarr_virtual::Error> {
use zarr_virtual::{EndpointPolicy, GetOptions, IcechunkRef, IcechunkStore, Store};

let repo = IcechunkStore::builder(backing)               // any `Store` (or `DynStore`) at repo root
    .version(IcechunkRef::tag("v1")?)                    // default: branch main
    .endpoints(EndpointPolicy::allow_prefixes(["s3://my-bucket/"])?)
    .open()
    .await?;
let hierarchy = repo.hierarchy();                        // sync & infallible (unlike KerchunkStore::open_hierarchy)
let chunk = repo.get("temp/c/0/0", GetOptions::default()).await?; // inline, native or virtual
# let _ = (hierarchy, chunk);
# Ok(())
# }
```

`IcechunkStore` reads Icechunk v1/v2 repositories: branches, tags and snapshots, lazily loaded extent-pruned manifests, and `config.yaml` `virtual_chunk_containers`.

## Implementing `Store`

`get(key, GetOptions)` returns `Option<GetResult>`; `GetOptions` carries the range (`GetRange::Bounded(ByteRange)` or `GetRange::Suffix(n)`), an `if_match` validator (mismatch → `ErrorKind::SourceChanged`) and a `max_bytes` bound your transport should enforce early (reporting `Error::new_limit` so callers can inspect `Error::limit_exceeded()`). `origin()` says whether the data is `Local` or `Remote`. Override `get_ranges` to coalesce ranges, `list_dir` to support listing (returning both immediate leaf objects and sub-directories), and `get_external` / `get_external_ranges` to serve virtual chunk targets: those take an `AuthorizedUri`, which only `EndpointPolicy::authorize` can produce. Wrap transport failures with `Error::backend(key, err)`; the original error stays reachable through `source()`.

## Untrusted manifests & safety caps

All limits live on `ReadLimits` (no hidden environment variables): `max_manifest_bytes` (32 MiB), `max_kerchunk_manifest_bytes` (128 MiB), `max_chunk_bytes` (128 MiB, applied to the bytes every read materialises: inline, store slice, byte range or whole object, through `get`, `get_ranges` and `get_many` alike), `max_cached_manifests` (256), `max_kerchunk_target_uri_bytes` (64 KiB) and `max_kerchunk_expanded_bytes` (512 MiB) for template expansion, and `max_hierarchy_nodes` / `max_hierarchy_metadata_bytes` for hierarchy walks.

Every external target goes through one `EndpointPolicy` before any backend read:

- Remote-origin stores (a remote backend, or a Kerchunk manifest loaded from a remote URI) never reach local targets (`file://`, bare and relative paths, unknown schemes).
- `RemoteTargets::PublicOnly` (default) refuses loopback / private / link-local / CGNAT / metadata hosts; `RemoteTargets::Prefixes` is an allowlist matched at clean boundaries, where a match is an explicit authorization; `RemoteTargets::Unrestricted` turns the check off.
- `LocalTargets::Forbidden` (default) refuses local targets; `AnyPath` allows traversal-free paths; `Under(roots)` confines them to filesystem roots.
- Icechunk repositories must declare `virtual_chunk_containers`; with none declared, virtual chunks are refused unless you opt in with `UndeclaredContainers::EndpointPolicyOnly`. An explicitly empty declaration refuses everything, and a declaration the scanner cannot read is an error, not an empty allowlist.

The crate does no I/O, so network adapters must still check *resolved* addresses (`policy::is_private_network_addr`), authorize each redirect hop (`EndpointPolicy::authorize_redirect`) or disable redirects, and should stop transfers that exceed `GetOptions::max_bytes` early.

## Cargo features

| Feature | Default | Enables |
|---|---|---|
| `kerchunk` | yes | `KerchunkStore` (pulls in `base64`) |
| `icechunk` | yes | `IcechunkStore` (pulls in `ruzstd`) |

With `default-features = false` you keep the `Store` / `ChunkResolver` traits, `VirtualStore`, `MemoryStore`, hierarchy discovery and metadata parsing. `serde_json` (`serde_json::Value` in metadata types) and `bytes` (`Bytes` payloads) are public dependencies and follow their 1.x semver.

MSRV: Rust 1.88.

## What this is not

- **Read-only.** If you need commits, transactions, or writes, use the official `icechunk` crate.
- **No chunk codecs or sharding.** This resolves and fetches raw chunk bytes and array metadata JSON; decode them with `zarrs`, `blosc-decode`, etc.
- **Hand-written FlatBuffer parser.** Icechunk is still evolving; compressed location dictionaries and non-regular chunk grids currently return an error of kind `ErrorKind::Unsupported`.

## License

[MIT](LICENSE)

## Release verification

Run the [oracle workflow](https://github.com/moradology/zarr-virtual/actions/workflows/oracle.yml)
manually on the candidate revision before tagging. Require a successful
**Verify release candidate** job on that same commit and its `v*` tag before
publishing. The job requires the independent comparison to pass and runs
`cargo publish --dry-run`. It does not publish.

Keep reference versions pinned and inputs reproducible. When updating a
reference, review fixture differences and document any tolerance or intentional
deviation alongside the comparison.
