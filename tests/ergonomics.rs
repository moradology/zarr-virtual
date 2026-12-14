//! Public trait bounds and fixture construction for downstream callers.

use std::hash::Hash;
use zarr_virtual::{ChunkKeyEncoding, MemoryStore, ReadLimits, ZarrHierarchy, ZarrVersion};

#[test]
fn metadata_traits() {
    fn clone_hash<T: Clone + Hash>() {}
    fn copy_hash<T: Copy + Hash>() {}
    fn hash_ord<T: Hash + Ord>() {}
    fn comparable<T: PartialEq>() {}
    clone_hash::<ReadLimits>();
    copy_hash::<ChunkKeyEncoding>();
    hash_ord::<ZarrVersion>();
    assert!(ZarrVersion::V2 < ZarrVersion::V3);
    comparable::<ZarrHierarchy>();
    #[cfg(feature = "icechunk")]
    hash_ord::<zarr_virtual::IcechunkRef>();
}

#[cfg(feature = "kerchunk")]
#[test]
fn builder_debug_does_not_require_store_debug() {
    use zarr_virtual::{Error, GetOptions, GetResult, KerchunkStore, Store};
    struct NonDebugStore;
    impl Store for NonDebugStore {
        fn origin(&self) -> zarr_virtual::Origin {
            zarr_virtual::Origin::Local
        }

        async fn get<'a>(
            &'a self,
            _: &'a str,
            _: GetOptions<'a>,
        ) -> Result<Option<GetResult>, Error> {
            Ok(None)
        }
    }
    let builder = KerchunkStore::builder(NonDebugStore);
    assert!(format!("{builder:?}").starts_with("KerchunkBuilder"));
}

#[test]
fn collect_and_extend_normalize_and_replace_keys() {
    let mut store: MemoryStore = [("/a/", "first"), ("a", "second")].into_iter().collect();
    assert_eq!(store.len(), 1);
    store.extend([("/a", "last"), ("b/", "new")]);
    assert_eq!(store.len(), 2);
    assert_eq!(store.remove("a").as_deref(), Some(&b"last"[..]));
    assert_eq!(store.remove("b").as_deref(), Some(&b"new"[..]));
}
