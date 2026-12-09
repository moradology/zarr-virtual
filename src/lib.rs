#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]
//! Pure-Rust, sans-IO, WASM-ready **read-only** virtual Zarr stores:
//! [Icechunk](https://icechunk.io) v1/v2 repositories and Kerchunk v1 reference JSON.
//!
//! The crate never opens a socket or a file. You implement (or reuse) [`ZarrStore`] over whatever
//! transport you have — `fetch` in the browser, `reqwest`, an object-store SDK, the filesystem —
//! and this crate turns a manifest into *where the bytes of each chunk live*:
//!
//! | You have | Use | What you get |
//! |---|---|---|
//! | A Kerchunk v1 JSON reference file | [`KerchunkStore`] | A [`ZarrStore`] + [`VirtualChunkResolver`] over inline / base64 / byte-range / whole-object references |
//! | An Icechunk v1 or v2 repository | [`IcechunkStore`] | A pinned-snapshot [`ZarrStore`] with lazy, extent-pruned manifest loading |
//! | Any store plus your own resolver | [`VirtualZarrStore`] | Adapter that routes keys through a [`VirtualChunkResolver`] |
//! | A list of chunk keys | [`fetch_chunk_payloads`] | Coalesced, concurrency-bounded raw chunk fetch |
//!
//! There are no `tokio`, `object_store`, AWS SDK, or Arrow dependencies, and the crate is
//! `#![forbid(unsafe_code)]`. It checks cleanly for `wasm32-unknown-unknown`.
//!
//! # Quickstart: Kerchunk
//!
//! ```
//! # #[cfg(feature = "kerchunk")]
//! # fn main() {
//! use zarr_virtual::{KerchunkStore, MemoryStore, ZarrHierarchy, ZarrStore};
//!
//! # futures_executor::block_on(async {
//! // The "remote" object that the manifest points into.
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
//! let store = KerchunkStore::from_json_bytes(
//!     backing,
//!     "manifest.json",
//!     &serde_json::to_vec(&manifest)?,
//! )?;
//!
//! let hierarchy: ZarrHierarchy = store.open_hierarchy().await?;
//! assert_eq!(hierarchy.array("temp").unwrap().shape, vec![2, 2]);
//!
//! assert_eq!(store.get("temp/0.0").await?, Some(vec![1, 2]));
//! assert_eq!(store.get("temp/1.0").await?, Some(vec![9, 10]));
//! assert_eq!(store.get("temp/9.9").await?, None); // hole: use the fill value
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
//! use std::sync::Arc;
//! use zarr_virtual::{IcechunkRef, IcechunkStore, VirtualStoreConfig, ZarrStore};
//!
//! # async fn demo(backing: Arc<dyn ZarrStore>) -> Result<(), zarr_virtual::VirtualStoreError> {
//! // `backing` addresses the repository root (`refs/`, `snapshots/`, `manifests/`, `chunks/`).
//! let config = VirtualStoreConfig::default().with_allowed_url_prefixes(["s3://my-bucket/"]);
//! let repo = IcechunkStore::open_with_config(
//!     backing,
//!     &IcechunkRef::from_parts(None, Some("main"), None)?,
//!     config,
//! )
//! .await?;
//! let hierarchy = repo.hierarchy();
//! let chunk = repo.get("temp/c/0/0").await?; // inline, native, or virtual: resolved for you
//! # let _ = (hierarchy, chunk);
//! # Ok(()) }
//! # }
//! # fn main() {}
//! ```
//!
//! # Security
//!
//! Manifests are untrusted input. A store whose [`ZarrStore::is_remote_store`] is `true` refuses
//! manifest targets that resolve to local paths (`file://`, `/etc/passwd`, relative paths);
//! [`VirtualStoreConfig::allowed_url_prefixes`] additionally restricts external URIs to an
//! allowlist matched at clean boundaries with percent-encoded traversal rejected; Icechunk
//! `virtual_chunk_containers` from `config.yaml` are enforced; and all manifest sizes and
//! per-chunk lengths are capped.
//! See [`policy`] for the endpoint rules applied to every external target.
//!
//! # Cargo features
//!
//! - `kerchunk` (default): [`KerchunkStore`] (pulls in `base64`).
//! - `icechunk` (default): [`IcechunkStore`] (pulls in `ruzstd`).
//!
//! With `default-features = false` the store traits, [`VirtualZarrStore`],
//! [`fetch_chunk_payloads`], hierarchy and metadata parsing remain available.

pub mod config;
pub mod error;
#[cfg(feature = "icechunk")]
mod flatbuffers;
pub mod hierarchy;
#[cfg(feature = "icechunk")]
#[cfg_attr(docsrs, doc(cfg(feature = "icechunk")))]
pub mod icechunk;
#[cfg(feature = "kerchunk")]
#[cfg_attr(docsrs, doc(cfg(feature = "kerchunk")))]
pub mod kerchunk;
pub mod meta;
pub mod policy;
pub mod store;
// Relative-reference resolution helpers are only consumed by the Kerchunk reader.
#[cfg_attr(not(feature = "kerchunk"), allow(dead_code))]
mod text;
#[cfg_attr(not(feature = "kerchunk"), allow(dead_code))]
mod uri;
pub mod virtual_store;

#[cfg(all(feature = "icechunk", any(test, feature = "__fixtures")))]
#[doc(hidden)]
pub mod fixture;
#[cfg(all(test, feature = "kerchunk", feature = "icechunk"))]
mod security_tests;

pub use config::VirtualStoreConfig;
pub use error::VirtualStoreError;
pub use hierarchy::{MemoryStore, OpenMode, ZarrHierarchy, ZarrNode};
#[cfg(feature = "icechunk")]
pub use icechunk::{IcechunkRef, IcechunkStore};
#[cfg(feature = "kerchunk")]
pub use kerchunk::{KerchunkStore, MAX_KERCHUNK_MANIFEST_BYTES, is_kerchunk_json_path};
pub use meta::{ArrayMeta, ChunkKeyEncoding, CodecSpec, GroupMeta, ZarrVersion};
pub use store::{
    BoxFuture, ChunkLocation, MaybeSend, MaybeSync, RangeWithValidator, ShardIndexTail,
    SuffixWithSize, SuffixWithSizeAndValidator, VirtualChunkResolver, ZarrStore,
    is_local_or_non_remote_uri,
};
pub use virtual_store::{ChunkTarget, VirtualZarrStore, fetch_chunk_payloads};
