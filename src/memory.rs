//! [`MemoryStore`]: an in-memory [`Store`] for tests, examples and pre-fetched data.

use std::collections::{BTreeMap, BTreeSet};

use bytes::Bytes;

use crate::error::Error;
use crate::policy::AuthorizedUri;
use crate::store::{GetOptions, GetRange, GetResult, Origin, Store, StoreFuture};

pub(crate) fn normalize_path(path: &str) -> String {
    path.trim_matches('/').to_string()
}

/// An in-memory [`Store`].
///
/// Keys are normalized by trimming leading and trailing `/`. External targets
/// ([`Store::get_external`]) are served from the same key space, looked up by the full URI, so
/// one `MemoryStore` can stand in for both a repository and the objects its manifest points at.
/// Its [`Origin`] is [`Origin::Local`] unless set with [`Self::with_origin`].
///
/// ```
/// use zarr_virtual::{ByteRange, GetOptions, GetRange, MemoryStore, Store};
///
/// # futures_executor::block_on(async {
/// let mut mem = MemoryStore::new();
/// mem.insert("a/b", b"hello".to_vec());
/// let opts = GetOptions::default().with_range(GetRange::Suffix(3));
/// let got = mem.get("a/b", opts).await?.unwrap();
/// assert_eq!((&got.bytes[..], got.total_size), (&b"llo"[..], Some(5)));
/// assert_eq!(mem.list_dir("a").await?, Some(vec!["b".to_string()]));
/// # Ok::<(), zarr_virtual::Error>(())
/// # }).unwrap();
/// ```
#[derive(Debug, Clone)]
pub struct MemoryStore {
    entries: BTreeMap<String, Bytes>,
    origin: Origin,
}

impl Default for MemoryStore {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
            origin: Origin::Local,
        }
    }
}

impl MemoryStore {
    /// An empty, local-origin store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Report `origin` from [`Store::origin`] (for example to exercise remote-origin policy).
    #[must_use]
    pub fn with_origin(mut self, origin: Origin) -> Self {
        self.origin = origin;
        self
    }

    /// Insert (or replace) `key`.
    pub fn insert(&mut self, key: impl Into<String>, value: impl Into<Bytes>) {
        self.entries
            .insert(normalize_path(&key.into()), value.into());
    }

    /// Remove `key`, returning its bytes.
    pub fn remove(&mut self, key: &str) -> Option<Bytes> {
        self.entries.remove(&normalize_path(key))
    }

    /// Number of stored objects.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the store holds no objects.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn serve(&self, key: &str, opts: &GetOptions<'_>) -> Result<Option<GetResult>, Error> {
        let Some(all) = self.entries.get(&normalize_path(key)) else {
            return Ok(None);
        };
        let total = all.len() as u64;
        let (start, end) = match opts.range {
            None => (0, total),
            Some(GetRange::Bounded(r)) if r.end() > total => {
                return Err(Error::invalid_input(format!(
                    "range {}..{} is out of bounds for a {total}-byte object",
                    r.offset(),
                    r.end()
                ))
                .with_key(key));
            }
            Some(GetRange::Bounded(r)) => (r.offset(), r.end()),
            Some(GetRange::Suffix(n)) => (total - n.min(total), total),
        };
        if let Some(max) = opts.max_bytes
            && end - start > max
        {
            return Err(Error::limit("response size in bytes", end - start, max).with_key(key));
        }
        // Both bounds lie within `all`, whose length is a `usize`.
        let bytes = all.slice(start as usize..end as usize);
        Ok(Some(GetResult::new(bytes).with_total_size(total)))
    }
}

impl Store for MemoryStore {
    fn get<'a>(&'a self, key: &'a str, opts: GetOptions<'a>) -> StoreFuture<'a, Option<GetResult>> {
        let res = self.serve(key, &opts);
        Box::pin(async move { res })
    }

    fn origin(&self) -> Origin {
        self.origin
    }

    fn list_dir<'a>(&'a self, prefix: &'a str) -> StoreFuture<'a, Option<Vec<String>>> {
        let norm = normalize_path(prefix);
        let mut children = BTreeSet::new();
        for key in self.entries.keys() {
            let rest = if norm.is_empty() {
                key.as_str()
            } else if let Some(r) = key.strip_prefix(&norm).and_then(|s| s.strip_prefix('/')) {
                r
            } else {
                continue;
            };
            let first = rest.split('/').next().unwrap_or(rest);
            if !first.is_empty() {
                children.insert(first.to_string());
            }
        }
        let list: Vec<String> = children.into_iter().collect();
        Box::pin(async move { Ok(Some(list)) })
    }

    fn get_external<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        opts: GetOptions<'a>,
    ) -> StoreFuture<'a, Option<GetResult>> {
        let res = self.serve(uri.as_str(), &opts);
        Box::pin(async move { res })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;
    use crate::store::ByteRange;
    use futures_executor::block_on;

    #[test]
    fn serves_ranges_suffixes_and_limits() {
        let mut mem = MemoryStore::new();
        mem.insert("/x/y/", b"0123456789".to_vec());
        let get = |opts| block_on(mem.get("x/y", opts));
        let bounded =
            GetOptions::default().with_range(GetRange::Bounded(ByteRange::new(2, 3).unwrap()));
        assert_eq!(&get(bounded).unwrap().unwrap().bytes[..], b"234");
        let past =
            GetOptions::default().with_range(GetRange::Bounded(ByteRange::new(8, 3).unwrap()));
        assert_eq!(get(past).unwrap_err().kind(), ErrorKind::InvalidInput);
        let suffix = GetOptions::default().with_range(GetRange::Suffix(0));
        let probe = get(suffix).unwrap().unwrap();
        assert_eq!((probe.bytes.len(), probe.total_size), (0, Some(10)));
        let capped = GetOptions::default().with_max_bytes(4);
        assert_eq!(get(capped).unwrap_err().kind(), ErrorKind::LimitExceeded);
        assert!(
            block_on(mem.get("missing", GetOptions::default()))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn lists_objects_and_directories() {
        let mut mem = MemoryStore::new();
        mem.insert("refs/branch.main/0001.json", b"{}".to_vec());
        mem.insert("refs/tag.v1/ref.json", b"{}".to_vec());
        mem.insert("zarr.json", b"{}".to_vec());
        assert_eq!(
            block_on(mem.list_dir("")).unwrap().unwrap(),
            vec!["refs", "zarr.json"]
        );
        assert_eq!(
            block_on(mem.list_dir("refs/")).unwrap().unwrap(),
            vec!["branch.main", "tag.v1"]
        );
        assert_eq!(
            block_on(mem.list_dir("refs/branch.main")).unwrap().unwrap(),
            vec!["0001.json"]
        );
        assert_eq!(mem.len(), 3);
        assert!(mem.remove("zarr.json").is_some());
        assert_eq!(
            MemoryStore::new().with_origin(Origin::Remote).origin(),
            Origin::Remote
        );
    }
}
