#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]
//! Pure-Rust, sans-IO, WASM-ready **read-only** virtual Zarr stores:
//! [Icechunk](https://icechunk.io) v1/v2 repositories and Kerchunk v1 reference JSON.
//!
//! The crate never opens a socket or a file. You implement the small [`Store`] trait over
//! whatever transport you have (`fetch` in the browser, `reqwest`, an object-store SDK, the
//! filesystem), and this crate turns a manifest into *where the bytes of each chunk live*, then
//! reads them through your store:
//!
//! | You have | Use | Hierarchy access | What you get |
//! |---|---|---|---|
//! | A Kerchunk v1 JSON reference file | [`KerchunkStore`] | `store.open_hierarchy().await?` *(async, fallible)* | A [`Store`] over inline, base64, byte-range and whole-object references |
//! | An Icechunk v1 or v2 repository | [`IcechunkStore`] | `repo.hierarchy()` *(sync, infallible)* | A [`Store`] over one pinned snapshot, with lazy, extent-pruned manifest loading |
//! | Any store plus your own [`ChunkResolver`] | [`VirtualStore`] | `ZarrHierarchy::open(&store, limits).await?` | The same read pipeline over your resolver |
//!
//! All three share one read pipeline: single reads ([`Store::get`]), range lists
//! ([`Store::get_ranges`]) and coalesced batches ([`Store::get_many`]) agree on holes, on
//! [`ReadLimits`], and on the [`EndpointPolicy`].
//!
//! There are no `tokio`, `object_store`, AWS SDK, or Arrow dependencies, and the crate is
//! `#![forbid(unsafe_code)]`. It checks cleanly for `wasm32-unknown-unknown`.
//!
//! # Quickstart: Kerchunk
//!
//! ```
//! # #[cfg(feature = "kerchunk")]
//! # fn main() {
//! use zarr_virtual::{
//!     EndpointPolicy, GetOptions, KerchunkStore, LocalTargets, MemoryStore, Store,
//! };
//!
//! # futures_executor::block_on(async {
//! // The object the manifest points into, served locally for this example.
//! let mut backing = MemoryStore::new();
//! backing.insert("data/granule.bin", vec![1u8, 2, 3, 4, 5, 6, 7, 8]);
//!
//! let manifest = serde_json::json!({
//!     "version": 1,
//!     "templates": { "d": "data" },
//!     "refs": {
//!         ".zgroup": "{\"zarr_format\":2}",
//!         "temp/.zarray": "{\"zarr_format\":2,\"shape\":[2,2],\"chunks\":[1,2],\"dtype\":\"|u1\",\"compressor\":null,\"fill_value\":0}",
//!         "temp/0.0": ["{{d}}/granule.bin", 0, 2],   // byte range
//!         "temp/1.0": "base64:CQo="                  // inline payload
//!     }
//! });
//! let store = KerchunkStore::builder(backing)
//!     .manifest_uri("manifest.json")
//!     // Local targets are refused unless you opt in.
//!     .endpoints(EndpointPolicy::default().local_targets(LocalTargets::AnyPath))
//!     .parse(&serde_json::to_vec(&manifest)?)?;
//!
//! let hierarchy = store.open_hierarchy().await?;
//! assert_eq!(hierarchy.array("temp").unwrap().shape, vec![2, 2]);
//!
//! let read = |key| store.get(key, GetOptions::default());
//! assert_eq!(&read("temp/0.0").await?.unwrap().bytes[..], &[1, 2]);
//! assert_eq!(&read("temp/1.0").await?.unwrap().bytes[..], &[9, 10]);
//! assert!(read("temp/9.9").await?.is_none()); // hole: use the fill value
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! # }).unwrap();
//! # }
//! # #[cfg(not(feature = "kerchunk"))]
//! # fn main() {}
//! ```
//!
//! # Quickstart: Icechunk
//!
//! ```no_run
//! # #[cfg(feature = "icechunk")]
//! # mod demo {
//! use zarr_virtual::{
//!     EndpointPolicy, GetOptions, IcechunkRef, IcechunkStore, Store,
//! };
//!
//! # async fn demo(backing: impl Store) -> Result<(), zarr_virtual::Error> {
//! // `backing` addresses the repository root (`refs/`, `snapshots/`, `manifests/`, `chunks/`).
//! // Any `Store` (or `DynStore`) works directly without boxing.
//! let policy = EndpointPolicy::allow_prefixes(["s3://my-bucket/"])?;
//! let repo = IcechunkStore::builder(backing)
//!     .version(IcechunkRef::tag("v1")?)
//!     .endpoints(policy)
//!     .open()
//!     .await?;
//! // Synchronous and infallible: the snapshot already holds every node's metadata.
//! let hierarchy = repo.hierarchy();
//! // Inline, native or virtual: resolved for you.
//! let chunk = repo.get("temp/c/0/0", GetOptions::default()).await?;
//! # let _ = (hierarchy, chunk);
//! # Ok(()) }
//! # }
//! # fn main() {}
//! ```
//!
//! # Implementing a custom `Store`
//!
//! Only [`Store::get`] and [`Store::origin`] are required. You can write `async fn get(...)`
//! directly (or return `impl Future<...> + MaybeSend`); futures are unboxed on both native
//! (`Send`) and `wasm32` (`!Send`) targets. Wrap heterogeneous stores in [`DynStore`] (which uses
//! [`StoreFuture`]) when you need dynamic dispatch:
//!
//! ```
//! use std::collections::HashMap;
//! use zarr_virtual::{
//!     Bytes, Error, ErrorKind, GetOptions, GetRange, GetResult, Origin, Store,
//! };
//!
//! struct MapStore(HashMap<String, Bytes>);
//!
//! impl Store for MapStore {
//!     async fn get(&self, key: &str, opts: GetOptions<'_>) -> Result<Option<GetResult>, Error> {
//!         let Some(data) = self.0.get(key) else {
//!             return Ok(None);
//!         };
//!         let total = data.len() as u64;
//!         let slice = match opts.range {
//!             None => data.clone(),
//!             Some(GetRange::Bounded(r)) if r.end() > total => {
//!                 return Err(
//!                     Error::new(ErrorKind::InvalidInput, "range out of bounds").with_key(key),
//!                 );
//!             }
//!             Some(GetRange::Bounded(r)) => data.slice(r.offset() as usize..r.end() as usize),
//!             Some(GetRange::Suffix(n)) => data.slice((total - n.min(total)) as usize..),
//!         };
//!         if let Some(max) = opts.max_bytes
//!             && slice.len() as u64 > max
//!         {
//!             return Err(
//!                 Error::new_limit("response bytes", slice.len() as u64, max).with_key(key),
//!             );
//!         }
//!         Ok(Some(GetResult::new(slice).with_total_size(total)))
//!     }
//!
//!     fn origin(&self) -> Origin {
//!         Origin::Local
//!     }
//! }
//!
//! # futures_executor::block_on(async {
//! let store = MapStore(HashMap::from([("hello".into(), Bytes::from_static(b"world"))]));
//! let opts = GetOptions::default().with_bounded_range(1, 3)?;
//! let got = store.get("hello", opts).await?.unwrap();
//! assert_eq!(&got.bytes[..], b"orl");
//! # Ok::<(), Error>(())
//! # }).unwrap();
//! ```
//!
//! # Security
//!
//! Manifests are untrusted input. Every external target passes one [`EndpointPolicy`] before
//! any backend read, and [`Store::get_external`] only accepts the [`AuthorizedUri`] that policy
//! issues. By default a remote-origin store never reaches local paths, private-network endpoints
//! are refused, local targets are refused, and an Icechunk repository must declare its
//! `virtual_chunk_containers` before any virtual chunk is served. All manifest sizes and
//! per-read lengths are capped by [`ReadLimits`]. See [`policy`] for the full rule set and what
//! network adapters must still check themselves.
//!
//! # Cargo features
//!
//! - `kerchunk` (default): [`KerchunkStore`] (pulls in `base64`).
//! - `icechunk` (default) provides [`IcechunkStore`] with Zstd metadata decoding via `blosc-decode`.
//! - `icechunk-dictionaries` enables `icechunk` and adds `ruzstd` for compressed v2 virtual
//!   chunk locations. Without it, manifests using these locations return [`ErrorKind::Unsupported`].
//!
//! With `default-features = false` the [`Store`] and [`ChunkResolver`] traits,
//! [`VirtualStore`], [`MemoryStore`], hierarchy discovery and metadata parsing remain available.

mod accounting;
mod error;
#[cfg(feature = "icechunk")]
mod flatbuffers;
mod hierarchy;
#[cfg(feature = "icechunk")]
mod icechunk;
mod json_lenient;
#[cfg(feature = "icechunk")]
mod json_scan;
#[cfg(feature = "kerchunk")]
mod kerchunk;
mod limits;
mod memory;
mod meta;
pub mod policy;
mod read;
mod store;
mod text;
// Relative-reference resolution helpers are only consumed by the Kerchunk reader.
#[cfg_attr(not(feature = "kerchunk"), allow(dead_code))]
mod uri;

#[cfg(all(feature = "icechunk", any(test, feature = "__fixtures")))]
#[doc(hidden)]
pub mod fixture;
#[cfg(all(test, feature = "kerchunk", feature = "icechunk"))]
mod security_tests;
#[cfg(test)]
mod testutil;

pub use bytes::Bytes;
pub use error::{Error, ErrorKind};
pub use hierarchy::{ArrayRef, Discovery, ZarrHierarchy, ZarrNode};
#[cfg(feature = "icechunk")]
#[cfg_attr(docsrs, doc(cfg(feature = "icechunk")))]
pub use icechunk::{
    ConfigYaml, IcechunkBuilder, IcechunkRef, IcechunkStore, RefName, SnapshotId,
    UndeclaredContainers,
};
#[cfg(feature = "kerchunk")]
#[cfg_attr(docsrs, doc(cfg(feature = "kerchunk")))]
pub use kerchunk::{
    KerchunkBuilder, KerchunkIndex, KerchunkStore, is_kerchunk_json_path, resolve_target_uri,
};
pub use limits::ReadLimits;
pub use memory::MemoryStore;
pub use meta::{
    ArrayMeta, ArrayOrder, ChunkKeyEncoding, CodecSpec, GroupMeta, ZarrVersion, validate_v3_array,
};
pub use policy::{AuthorizedUri, EndpointPolicy, LocalTargets, RemoteTargets, UrlPrefix};
pub use read::{Unresolved, VirtualStore};
pub use store::{
    ByteRange, ChunkLocation, ChunkResolver, ChunkValidator, DynChunkResolver, DynStore,
    GetOptions, GetRange, GetResult, MaybeSend, MaybeSync, Origin, Store, StoreFuture,
};

#[cfg(all(doctest, feature = "kerchunk"))]
#[doc = include_str!("../README.md")]
#[allow(dead_code)]
struct ReadmeDoctests;
