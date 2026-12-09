//! Zarr hierarchy discovery (v2/v3, consolidated or walked) and an in-memory [`ZarrStore`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::Value;

use crate::error::VirtualStoreError;
use crate::meta::{ArrayMeta, GroupMeta, ZarrVersion, object_map};
use crate::store::{BoxFuture, ZarrStore};

/// One node in a Zarr hierarchy: either a group or an array.
#[derive(Debug, Clone, PartialEq)]
pub enum ZarrNode {
    /// Group node.
    Group(GroupMeta),
    /// Array node.
    Array(ArrayMeta),
}

/// How [`ZarrHierarchy::open`] discovered the store's structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenMode {
    /// v3 `zarr.json` with inline `consolidated_metadata` (or a pre-parsed snapshot).
    V3Consolidated,
    /// Unconsolidated v3 group discovered by walking [`ZarrStore::list_dir`].
    V3Walked,
    /// Unconsolidated v3 group on a store without directory listing.
    V3Unlistable,
    /// v3 root array.
    V3RootArray,
    /// v2 `.zmetadata`.
    V2Consolidated,
    /// Unconsolidated v2 group discovered by walking [`ZarrStore::list_dir`].
    V2Walked,
    /// Unconsolidated v2 group on a store without directory listing.
    V2Unlistable,
    /// v2 root array.
    V2RootArray,
}

/// Maximum number of discovered nodes during unconsolidated hierarchy discovery.
pub const MAX_HIERARCHY_NODES: usize = 4_096;
/// Maximum cumulative raw metadata bytes retained during unconsolidated hierarchy discovery.
pub const MAX_HIERARCHY_METADATA_BYTES: usize = 64 * 1024 * 1024;

/// An opened Zarr v2 or v3 hierarchy (root group + descendants, or a single root array).
#[derive(Debug, Clone)]
pub struct ZarrHierarchy {
    /// Specification version.
    pub version: ZarrVersion,
    /// How the hierarchy was discovered.
    pub open_mode: OpenMode,
    /// Map from normalized node path (`""` for root, `"temp"`, `"0/elevation"`, …) to node.
    pub nodes: BTreeMap<String, ZarrNode>,
    /// Groups whose children could not be enumerated because [`ZarrStore::list_dir`] returned
    /// `Ok(None)`.
    pub unlistable_groups: BTreeSet<String>,
}

fn normalize_path(path: &str) -> String {
    path.trim_matches('/').to_string()
}

fn join_path(prefix: &str, child: &str) -> String {
    let p = prefix.trim_matches('/');
    let c = child.trim_matches('/');
    match (p.is_empty(), c.is_empty()) {
        (true, _) => c.to_string(),
        (_, true) => p.to_string(),
        _ => format!("{p}/{c}"),
    }
}

fn validate_v2_group(raw: &[u8]) -> Result<(), VirtualStoreError> {
    let v: Value = serde_json::from_slice(raw)?;
    match v.get("zarr_format").and_then(Value::as_u64) {
        Some(2) | None => Ok(()),
        Some(other) => Err(VirtualStoreError::UnsupportedVersion(other)),
    }
}

impl ZarrHierarchy {
    /// Construct a hierarchy from already-parsed Zarr v3 nodes (e.g. an Icechunk snapshot).
    pub fn from_v3_nodes(nodes: BTreeMap<String, ZarrNode>) -> Self {
        Self {
            version: ZarrVersion::V3,
            open_mode: OpenMode::V3Consolidated,
            nodes,
            unlistable_groups: BTreeSet::new(),
        }
    }

    /// Open a consolidated Zarr v2 hierarchy from already-fetched `.zmetadata` bytes.
    pub fn open_v2_consolidated_from_bytes(raw: &[u8]) -> Result<Self, VirtualStoreError> {
        let cons: Value = serde_json::from_slice(raw)?;
        let meta_map = cons
            .get("metadata")
            .and_then(Value::as_object)
            .ok_or(VirtualStoreError::MissingField { field: "metadata" })?;
        Self::from_v2_meta_entries(meta_map.iter().map(|(k, v)| (k.as_str(), v)))
    }

    /// Open a Zarr store by inspecting its root metadata keys.
    ///
    /// Probes, in order: `zarr.json` (v3, inline consolidated metadata opens in one GET),
    /// `.zmetadata` (v2 consolidated), `.zgroup` (v2 group, walked), `.zarray` (v2 root array).
    pub async fn open(store: &dyn ZarrStore) -> Result<Self, VirtualStoreError> {
        if let Some(raw) = store.get("zarr.json").await? {
            let root: Value = serde_json::from_slice(&raw)?;
            return Self::open_v3(store, &root).await;
        }
        if let Some(raw) = store.get(".zmetadata").await? {
            return Self::open_v2_consolidated_from_bytes(&raw);
        }
        if let Some(raw) = store.get(".zgroup").await? {
            validate_v2_group(&raw)?;
            let attrs = match store.get(".zattrs").await? {
                Some(bytes) => object_map(&serde_json::from_slice::<Value>(&bytes)?),
                None => BTreeMap::new(),
            };
            let mut nodes = BTreeMap::new();
            nodes.insert(
                String::new(),
                ZarrNode::Group(GroupMeta { attributes: attrs }),
            );
            let unlistable_groups = walk_group(store, ZarrVersion::V2, &mut nodes).await?;
            let open_mode = if unlistable_groups.is_empty() {
                OpenMode::V2Walked
            } else {
                OpenMode::V2Unlistable
            };
            return Ok(Self {
                version: ZarrVersion::V2,
                open_mode,
                nodes,
                unlistable_groups,
            });
        }
        if let Some(raw) = store.get(".zarray").await? {
            let zattrs = store.get(".zattrs").await?;
            let meta = ArrayMeta::from_v2(&raw, zattrs.as_deref())?;
            let mut nodes = BTreeMap::new();
            nodes.insert(String::new(), ZarrNode::Array(meta));
            return Ok(Self {
                version: ZarrVersion::V2,
                open_mode: OpenMode::V2RootArray,
                nodes,
                unlistable_groups: BTreeSet::new(),
            });
        }
        Err(VirtualStoreError::NotAZarrStore {
            searched: "zarr.json, .zmetadata, .zgroup, .zarray",
        })
    }

    async fn open_v3(store: &dyn ZarrStore, root_val: &Value) -> Result<Self, VirtualStoreError> {
        match root_val.get("zarr_format").and_then(Value::as_u64) {
            Some(3) | None => {}
            Some(other) => return Err(VirtualStoreError::UnsupportedVersion(other)),
        }
        let node_type = root_val
            .get("node_type")
            .and_then(Value::as_str)
            .unwrap_or("group");
        let mut nodes = BTreeMap::new();
        match node_type {
            "array" => {
                nodes.insert(
                    String::new(),
                    ZarrNode::Array(ArrayMeta::from_v3_value(root_val)?),
                );
                return Ok(Self {
                    version: ZarrVersion::V3,
                    open_mode: OpenMode::V3RootArray,
                    nodes,
                    unlistable_groups: BTreeSet::new(),
                });
            }
            "group" => {}
            other => {
                return Err(VirtualStoreError::BadField {
                    field: "node_type",
                    detail: format!("unexpected v3 node_type {other:?}"),
                });
            }
        }
        nodes.insert(
            String::new(),
            ZarrNode::Group(GroupMeta {
                attributes: root_val
                    .get("attributes")
                    .map(object_map)
                    .unwrap_or_default(),
            }),
        );
        if let Some(cons) = root_val.get("consolidated_metadata")
            && cons.get("kind").and_then(Value::as_str) == Some("inline")
            && let Some(meta_map) = cons.get("metadata").and_then(Value::as_object)
        {
            for (raw_path, entry) in meta_map {
                let path = normalize_path(raw_path);
                if path.is_empty() {
                    continue;
                }
                match entry
                    .get("node_type")
                    .and_then(Value::as_str)
                    .unwrap_or("group")
                {
                    "array" => {
                        nodes.insert(path, ZarrNode::Array(ArrayMeta::from_v3_value(entry)?));
                    }
                    "group" => {
                        let attributes =
                            entry.get("attributes").map(object_map).unwrap_or_default();
                        nodes.insert(path, ZarrNode::Group(GroupMeta { attributes }));
                    }
                    other => {
                        return Err(VirtualStoreError::BadField {
                            field: "consolidated_metadata.metadata[].node_type",
                            detail: format!("unexpected node_type {other:?} at {raw_path:?}"),
                        });
                    }
                }
            }
            return Ok(Self {
                version: ZarrVersion::V3,
                open_mode: OpenMode::V3Consolidated,
                nodes,
                unlistable_groups: BTreeSet::new(),
            });
        }
        let unlistable_groups = walk_group(store, ZarrVersion::V3, &mut nodes).await?;
        let open_mode = if unlistable_groups.is_empty() {
            OpenMode::V3Walked
        } else {
            OpenMode::V3Unlistable
        };
        Ok(Self {
            version: ZarrVersion::V3,
            open_mode,
            nodes,
            unlistable_groups,
        })
    }

    /// Build a consolidated v2 hierarchy from `(path_key, json_value)` metadata entries
    /// (`.zgroup`, `.zarray`, `.zattrs`). Shared by `.zmetadata` and Kerchunk manifests.
    pub fn from_v2_meta_entries<'a, I>(entries: I) -> Result<Self, VirtualStoreError>
    where
        I: IntoIterator<Item = (&'a str, &'a Value)>,
    {
        let mut zgroups: BTreeSet<String> = BTreeSet::new();
        let mut zarrays: BTreeMap<String, &Value> = BTreeMap::new();
        let mut zattrs: BTreeMap<String, &Value> = BTreeMap::new();
        for (key, val) in entries {
            let trimmed = key.trim_start_matches('/');
            if trimmed == ".zgroup" {
                zgroups.insert(String::new());
            } else if let Some(prefix) = trimmed.strip_suffix("/.zgroup") {
                zgroups.insert(normalize_path(prefix));
            } else if trimmed == ".zarray" {
                zarrays.insert(String::new(), val);
            } else if let Some(prefix) = trimmed.strip_suffix("/.zarray") {
                zarrays.insert(normalize_path(prefix), val);
            } else if trimmed == ".zattrs" {
                zattrs.insert(String::new(), val);
            } else if let Some(prefix) = trimmed.strip_suffix("/.zattrs") {
                zattrs.insert(normalize_path(prefix), val);
            }
        }
        let mut nodes = BTreeMap::new();
        for path in zgroups {
            let attributes = zattrs
                .get(&path)
                .copied()
                .map(object_map)
                .unwrap_or_default();
            nodes.insert(path, ZarrNode::Group(GroupMeta { attributes }));
        }
        for (path, zarray) in zarrays {
            let meta = ArrayMeta::from_v2_value(zarray, zattrs.get(&path).copied())?;
            nodes.insert(path, ZarrNode::Array(meta));
        }
        if nodes.is_empty() {
            return Err(VirtualStoreError::NotAZarrStore {
                searched: ".zmetadata entries (.zgroup / .zarray)",
            });
        }
        Ok(Self {
            version: ZarrVersion::V2,
            open_mode: OpenMode::V2Consolidated,
            nodes,
            unlistable_groups: BTreeSet::new(),
        })
    }

    /// True if the hierarchy was opened from consolidated metadata.
    pub fn is_consolidated(&self) -> bool {
        matches!(
            self.open_mode,
            OpenMode::V2Consolidated | OpenMode::V3Consolidated
        )
    }

    /// True if any group could not be enumerated for lack of directory listing.
    pub fn is_unlistable(&self) -> bool {
        !self.unlistable_groups.is_empty()
            || matches!(
                self.open_mode,
                OpenMode::V2Unlistable | OpenMode::V3Unlistable
            )
    }

    /// If the store is a bare root array (no enclosing group), returns its metadata.
    pub fn root_array(&self) -> Option<&ArrayMeta> {
        self.array("")
    }

    /// Look up an array by normalized path (`""` for a root array).
    pub fn array(&self, path: &str) -> Option<&ArrayMeta> {
        match self.nodes.get(&normalize_path(path)) {
            Some(ZarrNode::Array(meta)) => Some(meta),
            _ => None,
        }
    }

    /// Look up a group by normalized path (`""` for the root group).
    pub fn group(&self, path: &str) -> Option<&GroupMeta> {
        match self.nodes.get(&normalize_path(path)) {
            Some(ZarrNode::Group(meta)) => Some(meta),
            _ => None,
        }
    }

    /// Paths of every array in the hierarchy, in sorted order.
    pub fn array_paths(&self) -> impl Iterator<Item = &str> {
        self.nodes.iter().filter_map(|(p, n)| match n {
            ZarrNode::Array(_) => Some(p.as_str()),
            ZarrNode::Group(_) => None,
        })
    }
}

async fn walk_group(
    store: &dyn ZarrStore,
    version: ZarrVersion,
    nodes: &mut BTreeMap<String, ZarrNode>,
) -> Result<BTreeSet<String>, VirtualStoreError> {
    let mut unlistable = BTreeSet::new();
    let mut stack = vec![String::new()];
    let mut meta_bytes = 0usize;

    let mut charge = |added: usize, nodes_len: usize| -> Result<(), VirtualStoreError> {
        if nodes_len >= MAX_HIERARCHY_NODES {
            return Err(VirtualStoreError::CapExceeded {
                kind: "hierarchy nodes",
                computed: nodes_len + 1,
                cap: MAX_HIERARCHY_NODES,
            });
        }
        meta_bytes = meta_bytes.saturating_add(added);
        if meta_bytes > MAX_HIERARCHY_METADATA_BYTES {
            return Err(VirtualStoreError::CapExceeded {
                kind: "hierarchy metadata bytes",
                computed: meta_bytes,
                cap: MAX_HIERARCHY_METADATA_BYTES,
            });
        }
        Ok(())
    };

    while let Some(dir) = stack.pop() {
        let Some(children) = store.list_dir(&dir).await? else {
            unlistable.insert(normalize_path(&dir));
            continue;
        };
        for child in children {
            let child_path = join_path(&dir, &child);
            match version {
                ZarrVersion::V3 => {
                    let Some(raw) = store.get(&join_path(&child_path, "zarr.json")).await? else {
                        continue;
                    };
                    charge(raw.len(), nodes.len())?;
                    let val: Value = serde_json::from_slice(&raw)?;
                    match val
                        .get("node_type")
                        .and_then(Value::as_str)
                        .unwrap_or("group")
                    {
                        "array" => {
                            nodes.insert(
                                child_path,
                                ZarrNode::Array(ArrayMeta::from_v3_value(&val)?),
                            );
                        }
                        "group" => {
                            let attributes =
                                val.get("attributes").map(object_map).unwrap_or_default();
                            nodes.insert(
                                child_path.clone(),
                                ZarrNode::Group(GroupMeta { attributes }),
                            );
                            stack.push(child_path);
                        }
                        other => {
                            return Err(VirtualStoreError::BadField {
                                field: "node_type",
                                detail: format!(
                                    "unexpected v3 node_type {other:?} at {child_path:?}"
                                ),
                            });
                        }
                    }
                }
                ZarrVersion::V2 => {
                    let zarray = store.get(&join_path(&child_path, ".zarray")).await?;
                    let zgroup = if zarray.is_none() {
                        store.get(&join_path(&child_path, ".zgroup")).await?
                    } else {
                        None
                    };
                    let Some(raw) = zarray.as_ref().or(zgroup.as_ref()) else {
                        continue;
                    };
                    let zattrs = store.get(&join_path(&child_path, ".zattrs")).await?;
                    charge(raw.len() + zattrs.as_ref().map_or(0, Vec::len), nodes.len())?;
                    if zarray.is_some() {
                        let meta = ArrayMeta::from_v2(raw, zattrs.as_deref())?;
                        nodes.insert(child_path, ZarrNode::Array(meta));
                    } else {
                        validate_v2_group(raw)?;
                        let attributes = match zattrs {
                            Some(b) => object_map(&serde_json::from_slice::<Value>(&b)?),
                            None => BTreeMap::new(),
                        };
                        nodes.insert(
                            child_path.clone(),
                            ZarrNode::Group(GroupMeta { attributes }),
                        );
                        stack.push(child_path);
                    }
                }
            }
        }
    }
    Ok(unlistable)
}

/// In-memory [`ZarrStore`] with request counters, for tests and examples.
#[derive(Debug, Default)]
pub struct MemoryStore {
    entries: BTreeMap<String, Vec<u8>>,
    get_count: AtomicUsize,
    hit_count: AtomicUsize,
    range_count: AtomicUsize,
    bytes_read: AtomicUsize,
}

impl MemoryStore {
    /// Create an empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert (or replace) `key`.
    pub fn insert(&mut self, key: impl Into<String>, value: impl Into<Vec<u8>>) {
        self.entries
            .insert(normalize_path(&key.into()), value.into());
    }

    /// Total number of `get()` calls issued so far (including misses).
    pub fn get_count(&self) -> usize {
        self.get_count.load(Ordering::Relaxed)
    }

    /// Number of `get()` calls that found a key.
    pub fn hit_count(&self) -> usize {
        self.hit_count.load(Ordering::Relaxed)
    }

    /// Total number of `get_range()` calls issued so far.
    pub fn range_count(&self) -> usize {
        self.range_count.load(Ordering::Relaxed)
    }

    /// Total bytes transferred across `get()` and `get_range()`.
    pub fn bytes_read(&self) -> usize {
        self.bytes_read.load(Ordering::Relaxed)
    }
}

impl ZarrStore for MemoryStore {
    fn get<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
        let norm = normalize_path(key);
        self.get_count.fetch_add(1, Ordering::Relaxed);
        let found = self.entries.get(&norm).cloned();
        if let Some(ref b) = found {
            self.hit_count.fetch_add(1, Ordering::Relaxed);
            self.bytes_read.fetch_add(b.len(), Ordering::Relaxed);
        }
        Box::pin(async move { Ok(found) })
    }

    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
        let norm = normalize_path(key);
        self.range_count.fetch_add(1, Ordering::Relaxed);
        let res = match self.entries.get(&norm) {
            None => Ok(None),
            Some(all) => {
                let s = usize::try_from(start).unwrap_or(all.len());
                let e = usize::try_from(end).unwrap_or(all.len());
                if s > e || e > all.len() {
                    Err(VirtualStoreError::Io {
                        key: norm,
                        message: format!(
                            "range {start}..{end} out of bounds for len {}",
                            all.len()
                        ),
                    })
                } else {
                    self.bytes_read.fetch_add(e - s, Ordering::Relaxed);
                    Ok(Some(all[s..e].to_vec()))
                }
            }
        };
        Box::pin(async move { res })
    }

    fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, VirtualStoreError>> {
        let sz = self
            .entries
            .get(&normalize_path(key))
            .map(|v| v.len() as u64);
        Box::pin(async move { Ok(sz) })
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, VirtualStoreError>> {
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
            if let Some((first, _)) = rest.split_once('/')
                && !first.is_empty()
            {
                children.insert(first.to_string());
            }
        }
        let list: Vec<String> = children.into_iter().collect();
        Box::pin(async move { Ok(Some(list)) })
    }

    fn list_prefix_objects<'a>(
        &'a self,
        prefix: &'a str,
        max_keys: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, VirtualStoreError>> {
        let norm = normalize_path(prefix);
        let capped = max_keys.clamp(1, 1000);
        let mut out = BTreeSet::new();
        for key in self.entries.keys() {
            let rest = if norm.is_empty() {
                key.as_str()
            } else if let Some(r) = key.strip_prefix(&norm).and_then(|s| s.strip_prefix('/')) {
                r
            } else if prefix.ends_with('/') {
                continue;
            } else if let Some(r) = key.strip_prefix(&norm) {
                r
            } else {
                continue;
            };
            if !rest.is_empty() {
                out.insert(rest.to_string());
            }
        }
        let list: Vec<String> = out.into_iter().take(capped).collect();
        Box::pin(async move { Ok(Some(list)) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_executor::block_on;

    #[test]
    fn opens_v2_walked_and_v3_consolidated_hierarchies() {
        let mut mem = MemoryStore::new();
        mem.insert(".zgroup", br#"{"zarr_format":2}"#.to_vec());
        mem.insert(".zattrs", br#"{"title":"demo"}"#.to_vec());
        mem.insert("a/.zgroup", br#"{"zarr_format":2}"#.to_vec());
        mem.insert(
            "a/t/.zarray",
            br#"{"zarr_format":2,"shape":[2],"chunks":[1],"dtype":"<i4","compressor":null}"#
                .to_vec(),
        );
        mem.insert("a/t/0", vec![0u8; 4]);
        let h = block_on(ZarrHierarchy::open(&mem)).unwrap();
        assert_eq!(h.open_mode, OpenMode::V2Walked);
        assert_eq!(h.group("").unwrap().attributes["title"], "demo");
        assert_eq!(h.array("a/t").unwrap().shape, vec![2]);
        assert_eq!(h.array_paths().collect::<Vec<_>>(), vec!["a/t"]);

        let mut v3 = MemoryStore::new();
        v3.insert(
            "zarr.json",
            serde_json::to_vec(&serde_json::json!({
                "zarr_format": 3, "node_type": "group", "attributes": {"k": 1},
                "consolidated_metadata": {"kind": "inline", "metadata": {
                    "x": {"zarr_format": 3, "node_type": "array", "shape": [2], "data_type": "uint8",
                          "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}}}
                }}
            }))
            .unwrap(),
        );
        let h = block_on(ZarrHierarchy::open(&v3)).unwrap();
        assert!(h.is_consolidated());
        assert_eq!(h.array("/x/").unwrap().data_type, "uint8");

        assert!(matches!(
            block_on(ZarrHierarchy::open(&MemoryStore::new())),
            Err(VirtualStoreError::NotAZarrStore { .. })
        ));
    }

    #[test]
    fn memory_store_counts_requests_and_lists() {
        let mut mem = MemoryStore::new();
        mem.insert("refs/branch.main/0001.json", b"{}".to_vec());
        assert!(block_on(mem.get("missing")).unwrap().is_none());
        assert_eq!(
            block_on(mem.get("refs/branch.main/0001.json"))
                .unwrap()
                .unwrap(),
            b"{}"
        );
        assert_eq!(
            (mem.get_count(), mem.hit_count(), mem.bytes_read()),
            (2, 1, 2)
        );
        let keys = block_on(mem.list_prefix_objects("refs/branch.main/", 10))
            .unwrap()
            .unwrap();
        assert_eq!(keys, vec!["0001.json"]);
        assert!(block_on(mem.get_range("refs/branch.main/0001.json", 0, 9)).is_err());
    }
}
