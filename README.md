# `zarr-virtual`

Read virtual Zarr data (Icechunk v1/v2 repositories and Kerchunk v1 manifests) from a browser, an edge worker or your own HTTP client, in pure Rust, without pulling in a storage stack.

- **SSRF protection enforced by the type system.** Manifests are untrusted input. Every external read takes an `AuthorizedUri`, and only `EndpointPolicy` can issue one, so no code path reaches a manifest-supplied URL without passing the policy.
- **A two-method `Store`.** Implement `get` and `origin` over whatever transport you have. The trait works for `!Send` futures and is clean for `wasm32-unknown-unknown`. No `tokio`, `object_store`, cloud SDKs or Arrow.
- `#![forbid(unsafe_code)]`. MSRV: Rust 1.88. Extracted from [cogzilla](https://github.com/moradology/cogzilla).

## Example

```rust
use zarr_virtual::{
    ChunkLocation, ChunkResolver, EndpointPolicy, KerchunkStore, LocalTargets, MemoryStore, Store,
};

# futures_executor::block_on(async {
// The object the manifest points into (served from memory here).
let backing = MemoryStore::from([("data/granule.bin", vec![1u8, 2, 3, 4, 5, 6, 7, 8])]);

let manifest = serde_json::json!({
    "version": 1,
    "templates": { "d": "data" },
    "refs": {
        ".zgroup": "{\"zarr_format\":2}",
        "temp/.zarray": "{\"zarr_format\":2,\"shape\":[2,2],\"chunks\":[1,2],\"dtype\":\"|u1\",\"compressor\":null,\"fill_value\":0}",
        "temp/0.0": ["{{d}}/granule.bin", 0, 2],  // byte range
        "temp/1.0": "base64:CQo="                 // inline payload
    }
});
let store = KerchunkStore::builder(backing)
    .manifest_uri("manifest.json")
    // Local targets are refused unless you opt in.
    .endpoints(EndpointPolicy::default().local_targets(LocalTargets::AnyPath))
    .parse(&serde_json::to_vec(&manifest)?)?;

// Discover arrays, build chunk keys, read bytes.
let tree = store.open_hierarchy().await?;
for array in tree.arrays() {
    let key = array.chunk_key(&[0, 0])?; // "temp/0.0"
    let bytes = store.read(&key).await?.expect("chunk present");
    assert_eq!(&bytes[..], &[1, 2]);
}

// Build the numeric index once per array and reuse it across viewports.
let index = store.coordinate_index(tree.array_ref("temp").unwrap())?;
let mut locations = Vec::with_capacity(3);
index.resolve_coords_batch(&[[1, 0], [0, 0], [1, 0]], &mut locations)?;
assert_eq!(locations[0], locations[2]);

// Or ask only *where* a chunk lives, without reading it.
match store.resolve("temp/1.0").await? {
    Some(ChunkLocation::Inline(b)) => assert_eq!(&b[..], &[9, 10]),
    other => panic!("unexpected {other:?}"),
}
assert!(store.read("temp/9.9").await?.is_none()); // hole
# Ok::<(), Box<dyn std::error::Error>>(())
# }).unwrap();
```

Bring your own transport by implementing `Store` (see [`examples/custom_store.rs`](examples/custom_store.rs)):

```rust,ignore
impl Store for MyHttpStore {
    async fn get(&self, key: &str, opts: GetOptions<'_>) -> Result<Option<GetResult>, Error> {
        /* fetch `key`, honour opts.range / opts.max_bytes; None on 404 */
    }
    fn origin(&self) -> Origin { Origin::Remote }
}
```

## Install

The crate is not yet on crates.io. Depend on it from Git:

```toml
[dependencies]
zarr-virtual = { git = "https://github.com/moradology/zarr-virtual" }
```

Run a bundled example:

```sh
cargo run --example kerchunk_quickstart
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
let mut locations = Vec::new();
repo.resolve_coords_batch("temp", &[[0, 0], [1, 0]], &mut locations).await?;
# let _ = (hierarchy, chunk);
# Ok(())
# }
```

`IcechunkStore` reads Icechunk v1/v2 repositories: branches, tags and snapshots, lazily loaded extent-pruned manifests, and `config.yaml` `virtual_chunk_containers`.

## Resolving batches

Pass a slice of chunk-grid positions (`&[[u64; N]]`) and reuse the output vector. Each successful call replaces its contents in request order, including duplicates and `None` for holes. Rank and grid bounds follow `ArrayRef::chunk_key`. Discard the output on error. Resolving a location does not read the target or authorize external I/O.

Kerchunk scans the manifest once per index and borrows matching locations. Icechunk uses its existing numeric manifest maps and loads only manifests needed by unresolved positions. With warm manifests or a prepared index and enough output capacity, neither path allocates per batch.

## Implementing `Store`

`get(key, GetOptions)` returns `Option<GetResult>`; `GetOptions` carries the range (`GetRange::Bounded(ByteRange)` or `GetRange::Suffix(n)`), an `if_match` validator (mismatch → `ErrorKind::SourceChanged`) and a `max_bytes` bound your transport should enforce early (reporting `Error::new_limit` so callers can inspect `Error::limit_exceeded()`). `origin()` says whether the data is `Local` or `Remote`. Override `get_ranges` to coalesce ranges, `list_dir` to support listing (returning both immediate leaf objects and sub-directories), and `get_external` / `get_external_ranges` to serve virtual chunk targets: those take an `AuthorizedUri`, which only `EndpointPolicy::authorize` can produce. `file://` targets always carry a literal (not percent-encoded) path: Kerchunk references pass through as written, and Icechunk's URL-encoded `file://` locations (`sp%20ace.bin`) are decoded exactly once (`sp ace.bin`), so do not decode them again. Wrap transport failures with `Error::backend(key, err)`; the original error stays reachable through `source()`.

## Untrusted manifests & safety caps

All limits live on `ReadLimits` (no hidden environment variables): `max_manifest_bytes` (32 MiB), `max_kerchunk_manifest_bytes` (128 MiB), `max_chunk_bytes` (128 MiB, applied to the bytes every read materialises: inline, store slice, byte range or whole object, through `get`, `get_ranges` and `get_many` alike), `max_cached_manifests` (256), `max_kerchunk_target_uri_bytes` (64 KiB) and `max_kerchunk_expanded_bytes` (512 MiB) for template expansion, and `max_hierarchy_nodes` / `max_hierarchy_metadata_bytes` for hierarchy walks.

Every external target goes through one `EndpointPolicy` before any backend read:

- Remote-origin stores (a remote backend, or a Kerchunk manifest loaded from a remote URI) never reach local targets (`file://`, bare and relative paths, unknown schemes).
- `RemoteTargets::PublicOnly` (default) refuses loopback / private / link-local / CGNAT / metadata hosts; `RemoteTargets::Prefixes` is an allowlist matched at clean boundaries, where a match is an explicit authorization; `RemoteTargets::Unrestricted` turns the check off.
- `LocalTargets::Forbidden` (default) refuses local targets; `AnyPath` allows traversal-free paths; `Under(roots)` confines them to filesystem roots.
- Icechunk repositories must declare `virtual_chunk_containers`; with none declared, virtual chunks are refused unless you opt in with `UndeclaredContainers::EndpointPolicyOnly`. An explicitly empty declaration refuses everything, and a declaration the scanner cannot read is an error, not an empty allowlist. Only each container's own `url_prefix` counts; prefixes inside nested settings (such as a store's `prefix:`) are ignored, and duplicate keys are rejected.

The crate does no I/O, so network adapters must still check *resolved* addresses (`policy::is_private_network_addr`), authorize each redirect hop (`EndpointPolicy::authorize_redirect`) or disable redirects, and should stop transfers that exceed `GetOptions::max_bytes` early.

## Cargo features

| Feature | Default | Enables |
|---|---|---|
| `kerchunk` | yes | `KerchunkStore` (pulls in `base64`) |
| `icechunk` | yes | `IcechunkStore` with Zstd metadata decoding via `blosc-decode` |
| `icechunk-dictionaries` | no | `icechunk` plus trained Zstd dictionaries for compressed v2 virtual chunk locations via `ruzstd` |

Enable `icechunk-dictionaries` for repositories with compressed virtual chunk locations. Icechunk 2.x can write these by default starting at 1,000 virtual references per manifest. Without the feature, reading such a manifest returns `ErrorKind::Unsupported`.

With `default-features = false` you keep the `Store` / `ChunkResolver` traits, `VirtualStore`, `MemoryStore`, hierarchy discovery and metadata parsing. `serde_json` (`serde_json::Value` in metadata types) and `bytes` (`Bytes` payloads) are public dependencies and follow their 1.x semver.

MSRV: Rust 1.88.

## What this is not

- **Read-only.** If you need commits, transactions, or writes, use the official `icechunk` crate.
- **No chunk codecs or sharding.** This resolves and fetches raw chunk bytes and array metadata JSON; decode them with `zarrs`, `blosc-decode`, etc.
- **Not a full Icechunk client.** The FlatBuffer and FlexBuffers parsers are hand-written and track the published format. Non-regular chunk grids return `ErrorKind::Unsupported`.

## Testing

```sh
cargo test --all-features
cargo test --doc --all-features
cargo bench --bench coords
cargo bench --manifest-path benches/criterion/Cargo.toml --target-dir target
tests/oracle/run.sh   # differential oracle; needs `uv` and network access
```

The oracle generates fixtures with pinned reference implementations (fsspec's `ReferenceFileSystem` and the Python `icechunk` package, writing on-disk spec v1 and v2) and checks that `zarr-virtual` returns the same bytes. CI runs it on every pull request. Releases are tagged only after the oracle passes on the tagged commit; see [RELEASING.md](RELEASING.md).

## License

[MIT](LICENSE). See [NOTICE](NOTICE) for format attribution. This crate is an independent implementation of the Icechunk and Kerchunk formats and is not affiliated with their maintainers.
