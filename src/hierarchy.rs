//! Zarr hierarchy discovery (v2/v3, consolidated or walked).

use std::collections::{BTreeMap, BTreeSet};

use bytes::Bytes;
use serde_json::Value;

use crate::error::{Error, ErrorKind};
use crate::limits::ReadLimits;
use crate::memory::normalize_path;
use crate::meta::{
    ArrayMeta, GroupMeta, ZarrVersion, check_v3_group_extensions, check_zarr_format,
    parse_v2_zattrs, parse_v3_attributes,
};
use crate::store::{GetOptions, Store};

/// One node in a Zarr hierarchy: either a group or an array.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ZarrNode {
    /// Group node.
    Group(GroupMeta),
    /// Array node.
    Array(ArrayMeta),
}

/// How [`ZarrHierarchy::open`] discovered the store's structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Discovery {
    /// From consolidated metadata (v2 `.zmetadata`, v3 inline `consolidated_metadata`, a Kerchunk
    /// manifest, or an Icechunk snapshot): complete, in one read.
    Consolidated,
    /// By walking [`Store::list_dir`]: complete.
    Listed,
    /// By walking [`Store::list_dir`], but some groups could not be listed; see
    /// [`ZarrHierarchy::unlistable_groups`].
    Partial,
    /// The store root is a single array.
    RootArray,
}

/// An opened Zarr v2 or v3 hierarchy (root group and descendants, or a single root array).
#[derive(Debug, Clone)]
pub struct ZarrHierarchy {
    version: ZarrVersion,
    discovery: Discovery,
    nodes: BTreeMap<String, ZarrNode>,
    /// Non-empty exactly when `discovery` is [`Discovery::Partial`].
    unlistable: BTreeSet<String>,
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

fn validate_v2_group_value(v: &Value) -> Result<(), Error> {
    check_zarr_format(v, 2)
}

fn validate_v2_group(raw: &[u8]) -> Result<(), Error> {
    let v: Value = serde_json::from_slice(raw)?;
    validate_v2_group_value(&v)
}

fn v3_node_type<'a>(val: &'a Value, path: &str) -> Result<&'a str, Error> {
    check_zarr_format(val, 3)?;
    match val.get("node_type") {
        None => Ok("group"),
        Some(Value::String(s)) => Ok(s.as_str()),
        Some(other) => Err(Error::invalid_metadata(format!(
            "unexpected v3 node_type {other} at {path:?}"
        ))),
    }
}

pub(crate) fn unsupported_version(v: u64) -> Error {
    Error::new(
        ErrorKind::Unsupported,
        format!("unsupported format version {v}"),
    )
}

fn not_a_zarr_store(searched: &str) -> Error {
    Error::new(
        ErrorKind::NotAZarrStore,
        format!("no Zarr hierarchy found (looked for {searched})"),
    )
}

/// Metadata documents that live next to nodes rather than naming them.
fn is_metadata_name(name: &str) -> bool {
    matches!(
        name,
        "zarr.json" | ".zgroup" | ".zarray" | ".zattrs" | ".zmetadata"
    )
}

async fn fetch<S: Store + ?Sized>(
    store: &S,
    key: &str,
    limits: &ReadLimits,
) -> Result<Option<Bytes>, Error> {
    let cap = u64::try_from(limits.max_hierarchy_metadata_bytes()).unwrap_or(u64::MAX);
    Ok(store
        .get(key, GetOptions::default().with_max_bytes(cap))
        .await?
        .map(|r| r.bytes))
}

impl ZarrHierarchy {
    /// A hierarchy from already-parsed Zarr v3 nodes (an Icechunk snapshot).
    #[cfg(feature = "icechunk")]
    pub(crate) fn from_v3_nodes(nodes: BTreeMap<String, ZarrNode>) -> Self {
        Self {
            version: ZarrVersion::V3,
            discovery: Discovery::Consolidated,
            nodes,
            unlistable: BTreeSet::new(),
        }
    }

    fn walked(
        version: ZarrVersion,
        nodes: BTreeMap<String, ZarrNode>,
        unlistable: BTreeSet<String>,
    ) -> Self {
        let discovery = if unlistable.is_empty() {
            Discovery::Listed
        } else {
            Discovery::Partial
        };
        Self {
            version,
            discovery,
            nodes,
            unlistable,
        }
    }

    fn root_array_of(version: ZarrVersion, meta: ArrayMeta) -> Self {
        Self {
            version,
            discovery: Discovery::RootArray,
            nodes: BTreeMap::from([(String::new(), ZarrNode::Array(meta))]),
            unlistable: BTreeSet::new(),
        }
    }

    /// Open a Zarr store by inspecting its root metadata keys.
    ///
    /// Probes, in order: `zarr.json` (v3; inline consolidated metadata opens in one read),
    /// `.zmetadata` (v2 consolidated), `.zgroup` (v2 group, walked), `.zarray` (v2 root array).
    /// Walking obeys [`ReadLimits::max_hierarchy_nodes`] and
    /// [`ReadLimits::max_hierarchy_metadata_bytes`].
    pub async fn open<S: Store + ?Sized>(store: &S, limits: &ReadLimits) -> Result<Self, Error> {
        if let Some(raw) = fetch(store, "zarr.json", limits).await? {
            let root: Value = serde_json::from_slice(&raw)?;
            return Self::open_v3(store, &root, raw.len(), limits).await;
        }
        if let Some(raw) = fetch(store, ".zmetadata", limits).await? {
            return Self::open_v2_consolidated(&raw);
        }
        if let Some(raw) = fetch(store, ".zgroup", limits).await? {
            validate_v2_group(&raw)?;
            let (attrs, zattrs_len) = match fetch(store, ".zattrs", limits).await? {
                Some(bytes) => {
                    let v: Value = serde_json::from_slice(&bytes)?;
                    (parse_v2_zattrs(Some(&v))?, bytes.len())
                }
                None => (BTreeMap::new(), 0),
            };
            let mut nodes = BTreeMap::new();
            nodes.insert(String::new(), ZarrNode::Group(GroupMeta::new(attrs)));
            let root_bytes = raw.len() + zattrs_len;
            let unlistable =
                walk_group(store, ZarrVersion::V2, &mut nodes, root_bytes, limits).await?;
            return Ok(Self::walked(ZarrVersion::V2, nodes, unlistable));
        }
        if let Some(raw) = fetch(store, ".zarray", limits).await? {
            let zattrs = fetch(store, ".zattrs", limits).await?;
            let meta = ArrayMeta::from_v2(&raw, zattrs.as_deref())?;
            return Ok(Self::root_array_of(ZarrVersion::V2, meta));
        }
        Err(not_a_zarr_store("zarr.json, .zmetadata, .zgroup, .zarray"))
    }

    /// A consolidated v2 hierarchy from `.zmetadata` bytes.
    fn open_v2_consolidated(raw: &[u8]) -> Result<Self, Error> {
        let cons: Value = serde_json::from_slice(raw)?;
        let obj = cons
            .as_object()
            .ok_or_else(|| Error::invalid_metadata(".zmetadata must be a JSON object"))?;
        match obj.get("zarr_consolidated_format") {
            Some(v) => match v.as_u64() {
                Some(1) => {}
                Some(other) => return Err(unsupported_version(other)),
                None => {
                    return Err(Error::invalid_metadata(format!(
                        ".zmetadata zarr_consolidated_format must be integer 1, got {v}"
                    )));
                }
            },
            None => {
                return Err(Error::invalid_metadata(
                    ".zmetadata is missing \"zarr_consolidated_format\"",
                ));
            }
        }
        let meta_map = obj
            .get("metadata")
            .and_then(Value::as_object)
            .ok_or_else(|| Error::invalid_metadata(".zmetadata is missing \"metadata\""))?;
        Self::from_v2_meta_entries(meta_map.iter().map(|(k, v)| (k.as_str(), v)))
    }

    async fn open_v3<S: Store + ?Sized>(
        store: &S,
        root_val: &Value,
        root_bytes: usize,
        limits: &ReadLimits,
    ) -> Result<Self, Error> {
        match v3_node_type(root_val, "")? {
            "array" => {
                let meta = ArrayMeta::from_v3_value(root_val)?;
                return Ok(Self::root_array_of(ZarrVersion::V3, meta));
            }
            "group" => {}
            other => {
                return Err(Error::invalid_metadata(format!(
                    "unexpected v3 node_type {other:?}"
                )));
            }
        }
        check_v3_group_extensions(root_val)?;
        let mut nodes = BTreeMap::new();
        nodes.insert(
            String::new(),
            ZarrNode::Group(GroupMeta::new(parse_v3_attributes(root_val)?)),
        );
        if let Some(cons) = root_val.get("consolidated_metadata")
            && cons.get("kind").and_then(Value::as_str) == Some("inline")
            && let Some(meta_map) = cons.get("metadata").and_then(Value::as_object)
        {
            for (raw_path, entry) in meta_map {
                let path = normalize_path(raw_path).to_string();
                if path.is_empty() {
                    continue;
                }
                match v3_node_type(entry, raw_path)? {
                    "array" => {
                        nodes.insert(path, ZarrNode::Array(ArrayMeta::from_v3_value(entry)?));
                    }
                    "group" => {
                        check_v3_group_extensions(entry)?;
                        let attributes = parse_v3_attributes(entry)?;
                        nodes.insert(path, ZarrNode::Group(GroupMeta::new(attributes)));
                    }
                    other => {
                        return Err(Error::invalid_metadata(format!(
                            "unexpected consolidated node_type {other:?} at {raw_path:?}"
                        )));
                    }
                }
            }
            return Ok(Self {
                version: ZarrVersion::V3,
                discovery: Discovery::Consolidated,
                nodes,
                unlistable: BTreeSet::new(),
            });
        }
        let unlistable = walk_group(store, ZarrVersion::V3, &mut nodes, root_bytes, limits).await?;
        Ok(Self::walked(ZarrVersion::V3, nodes, unlistable))
    }

    /// A consolidated v2 hierarchy from `(path_key, json_value)` metadata entries (`.zgroup`,
    /// `.zarray`, `.zattrs`). Shared by `.zmetadata` and Kerchunk manifests.
    pub(crate) fn from_v2_meta_entries<'a, I>(entries: I) -> Result<Self, Error>
    where
        I: IntoIterator<Item = (&'a str, &'a Value)>,
    {
        let mut zgroups: BTreeMap<String, &Value> = BTreeMap::new();
        let mut zarrays: BTreeMap<String, &Value> = BTreeMap::new();
        let mut zattrs: BTreeMap<String, &Value> = BTreeMap::new();
        for (key, val) in entries {
            let trimmed = key.trim_start_matches('/');
            if trimmed == ".zgroup" {
                zgroups.insert(String::new(), val);
            } else if let Some(prefix) = trimmed.strip_suffix("/.zgroup") {
                zgroups.insert(normalize_path(prefix).to_string(), val);
            } else if trimmed == ".zarray" {
                zarrays.insert(String::new(), val);
            } else if let Some(prefix) = trimmed.strip_suffix("/.zarray") {
                zarrays.insert(normalize_path(prefix).to_string(), val);
            } else if trimmed == ".zattrs" {
                zattrs.insert(String::new(), val);
            } else if let Some(prefix) = trimmed.strip_suffix("/.zattrs") {
                zattrs.insert(normalize_path(prefix).to_string(), val);
            }
        }
        let mut nodes = BTreeMap::new();
        for (path, zgroup) in &zgroups {
            validate_v2_group_value(zgroup)?;
            let attributes = parse_v2_zattrs(zattrs.get(path).copied())?;
            nodes.insert(path.clone(), ZarrNode::Group(GroupMeta::new(attributes)));
        }
        for (path, zarray) in zarrays {
            if zgroups.contains_key(&path) {
                return Err(Error::invalid_metadata(format!(
                    "conflicting .zgroup and .zarray metadata at {path:?}"
                )));
            }
            let meta = ArrayMeta::from_v2_value(zarray, zattrs.get(&path).copied())?;
            nodes.insert(path, ZarrNode::Array(meta));
        }
        if nodes.is_empty() {
            return Err(not_a_zarr_store("consolidated .zgroup / .zarray entries"));
        }
        Ok(Self {
            version: ZarrVersion::V2,
            discovery: Discovery::Consolidated,
            nodes,
            unlistable: BTreeSet::new(),
        })
    }

    /// Specification version of the hierarchy.
    pub fn version(&self) -> ZarrVersion {
        self.version
    }

    /// How the hierarchy was discovered.
    pub fn discovery(&self) -> Discovery {
        self.discovery
    }

    /// Every node, keyed by normalized path (`""` for the root, `"temp"`, `"0/elevation"`, …).
    pub fn nodes(&self) -> &BTreeMap<String, ZarrNode> {
        &self.nodes
    }

    /// Groups whose children could not be enumerated. Non-empty exactly when
    /// [`Self::discovery`] is [`Discovery::Partial`].
    pub fn unlistable_groups(&self) -> &BTreeSet<String> {
        &self.unlistable
    }

    /// Look up any node by path (leading and trailing `/` ignored).
    pub fn node(&self, path: &str) -> Option<&ZarrNode> {
        self.nodes.get(normalize_path(path))
    }

    /// If the store is a bare root array, its metadata.
    pub fn root_array(&self) -> Option<&ArrayMeta> {
        self.array("")
    }

    /// Look up an array by path (`""` for a root array).
    pub fn array(&self, path: &str) -> Option<&ArrayMeta> {
        match self.node(path) {
            Some(ZarrNode::Array(meta)) => Some(meta),
            _ => None,
        }
    }

    /// Look up a group by path (`""` for the root group).
    pub fn group(&self, path: &str) -> Option<&GroupMeta> {
        match self.node(path) {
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

async fn walk_group<S: Store + ?Sized>(
    store: &S,
    version: ZarrVersion,
    nodes: &mut BTreeMap<String, ZarrNode>,
    root_bytes: usize,
    limits: &ReadLimits,
) -> Result<BTreeSet<String>, Error> {
    let mut unlistable = BTreeSet::new();
    let mut stack = vec![String::new()];
    let mut meta_bytes = 0usize;
    let max_nodes = limits.max_hierarchy_nodes();
    let max_bytes = limits.max_hierarchy_metadata_bytes();

    let mut charge = |added: usize, nodes_len: usize| -> Result<(), Error> {
        if nodes_len >= max_nodes {
            return Err(Error::limit(
                "hierarchy node count",
                nodes_len as u64 + 1,
                max_nodes as u64,
            ));
        }
        meta_bytes = meta_bytes.saturating_add(added);
        if meta_bytes > max_bytes {
            return Err(Error::limit(
                "hierarchy metadata bytes",
                meta_bytes as u64,
                max_bytes as u64,
            ));
        }
        Ok(())
    };

    // The root node was inserted by the caller; it counts against both budgets.
    charge(root_bytes, 0)?;

    while let Some(dir) = stack.pop() {
        let Some(children) = store.list_dir(&dir).await? else {
            unlistable.insert(normalize_path(&dir).to_string());
            continue;
        };
        for child in children {
            if is_metadata_name(&child) {
                continue;
            }
            let child_path = join_path(&dir, &child);
            match version {
                ZarrVersion::V3 => {
                    let Some(raw) =
                        fetch(store, &join_path(&child_path, "zarr.json"), limits).await?
                    else {
                        continue;
                    };
                    charge(raw.len(), nodes.len())?;
                    let val: Value = serde_json::from_slice(&raw)?;
                    match v3_node_type(&val, &child_path)? {
                        "array" => {
                            nodes.insert(
                                child_path,
                                ZarrNode::Array(ArrayMeta::from_v3_value(&val)?),
                            );
                        }
                        "group" => {
                            check_v3_group_extensions(&val)?;
                            let attributes = parse_v3_attributes(&val)?;
                            nodes.insert(
                                child_path.clone(),
                                ZarrNode::Group(GroupMeta::new(attributes)),
                            );
                            stack.push(child_path);
                        }
                        other => {
                            return Err(Error::invalid_metadata(format!(
                                "unexpected v3 node_type {other:?} at {child_path:?}"
                            )));
                        }
                    }
                }
                ZarrVersion::V2 => {
                    let zarray = fetch(store, &join_path(&child_path, ".zarray"), limits).await?;
                    let zgroup = if zarray.is_none() {
                        fetch(store, &join_path(&child_path, ".zgroup"), limits).await?
                    } else {
                        None
                    };
                    let Some(raw) = zarray.as_ref().or(zgroup.as_ref()) else {
                        continue;
                    };
                    let zattrs = fetch(store, &join_path(&child_path, ".zattrs"), limits).await?;
                    charge(
                        raw.len() + zattrs.as_ref().map_or(0, Bytes::len),
                        nodes.len(),
                    )?;
                    if zarray.is_some() {
                        let meta = ArrayMeta::from_v2(raw, zattrs.as_deref())?;
                        nodes.insert(child_path, ZarrNode::Array(meta));
                    } else {
                        validate_v2_group(raw)?;
                        let attributes = match zattrs {
                            Some(b) => {
                                let v: Value = serde_json::from_slice(&b)?;
                                parse_v2_zattrs(Some(&v))?
                            }
                            None => BTreeMap::new(),
                        };
                        nodes.insert(
                            child_path.clone(),
                            ZarrNode::Group(GroupMeta::new(attributes)),
                        );
                        stack.push(child_path);
                    }
                }
            }
        }
    }
    Ok(unlistable)
}

#[cfg(test)]
mod tests {
    use std::future::Future;

    use super::*;
    use crate::memory::MemoryStore;
    use crate::store::{GetResult, MaybeSend, Origin};
    use futures_executor::block_on;

    fn open(store: &(impl Store + ?Sized)) -> Result<ZarrHierarchy, Error> {
        block_on(ZarrHierarchy::open(store, &ReadLimits::default()))
    }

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
        let h = open(&mem).unwrap();
        assert_eq!(h.discovery(), Discovery::Listed);
        assert_eq!(h.version(), ZarrVersion::V2);
        assert_eq!(h.group("").unwrap().attributes["title"], "demo");
        assert_eq!(h.array("a/t").unwrap().shape, vec![2]);
        assert_eq!(h.array_paths().collect::<Vec<_>>(), vec!["a/t"]);
        assert!(h.unlistable_groups().is_empty());

        let mut v3 = MemoryStore::new();
        v3.insert(
            "zarr.json",
            serde_json::to_vec(&serde_json::json!({
                "zarr_format": 3, "node_type": "group", "attributes": {"k": 1},
                "consolidated_metadata": {"kind": "inline", "metadata": {
                    "x": {"zarr_format": 3, "node_type": "array", "shape": [2], "data_type": "uint8",
                          "fill_value": 0,
                          "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}}}
                }}
            }))
            .unwrap(),
        );
        let h = open(&v3).unwrap();
        assert_eq!(h.discovery(), Discovery::Consolidated);
        assert_eq!(h.array("/x/").unwrap().data_type, "uint8");

        assert_eq!(
            open(&MemoryStore::new()).unwrap_err().kind(),
            ErrorKind::NotAZarrStore
        );
    }

    #[derive(Debug)]
    struct Unlistable(MemoryStore);
    impl Store for Unlistable {
        fn get<'a>(
            &'a self,
            key: &'a str,
            opts: GetOptions<'a>,
        ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
            self.0.get(key, opts)
        }
        fn origin(&self) -> Origin {
            Origin::Remote
        }
    }

    #[test]
    fn unlistable_walks_are_partial_and_walks_are_capped() {
        let mut mem = MemoryStore::new();
        mem.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group"}"#.to_vec(),
        );
        let h = open(&Unlistable(mem.clone())).unwrap();
        assert_eq!(h.discovery(), Discovery::Partial);
        assert_eq!(h.unlistable_groups().iter().collect::<Vec<_>>(), vec![""]);

        for i in 0..4 {
            mem.insert(
                format!("g{i}/zarr.json"),
                br#"{"zarr_format":3,"node_type":"group"}"#.to_vec(),
            );
        }
        let limits = ReadLimits::default().with_max_hierarchy_nodes(3);
        let err = block_on(ZarrHierarchy::open(&mem, &limits)).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::LimitExceeded);
        let limits = ReadLimits::default().with_max_hierarchy_metadata_bytes(40);
        let err = block_on(ZarrHierarchy::open(&mem, &limits)).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::LimitExceeded);
        assert_eq!(open(&mem).unwrap().nodes().len(), 5);
    }

    #[test]
    fn walk_budgets_include_the_root() {
        let mut v2 = MemoryStore::new();
        v2.insert(".zgroup", br#"{"zarr_format":2}"#.to_vec());
        v2.insert(".zattrs", b"{}".to_vec());
        // 19 bytes of root metadata exceed a 16-byte walk budget even with no children.
        let tight = ReadLimits::default().with_max_hierarchy_metadata_bytes(16);
        let err = block_on(ZarrHierarchy::open(&v2, &tight)).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::LimitExceeded);
        // The root itself is a node.
        let none = ReadLimits::default().with_max_hierarchy_nodes(0);
        let err = block_on(ZarrHierarchy::open(&v2, &none)).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::LimitExceeded);
        let exact = ReadLimits::default()
            .with_max_hierarchy_nodes(1)
            .with_max_hierarchy_metadata_bytes(19);
        assert!(block_on(ZarrHierarchy::open(&v2, &exact)).is_ok());

        let mut v3 = MemoryStore::new();
        v3.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group"}"#.to_vec(),
        );
        let err = block_on(ZarrHierarchy::open(&v3, &none)).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    }

    #[test]
    fn rejects_malformed_group_consolidated_and_attribute_metadata() {
        let mut s = MemoryStore::new();
        s.insert(".zgroup", br#"{"zarr_format":"2"}"#.to_vec());
        assert_eq!(open(&s).unwrap_err().kind(), ErrorKind::InvalidMetadata);

        let mut s = MemoryStore::new();
        s.insert(
            ".zmetadata",
            br#"{"zarr_consolidated_format":2,"metadata":{".zgroup":{"zarr_format":2}}}"#.to_vec(),
        );
        assert_eq!(open(&s).unwrap_err().kind(), ErrorKind::Unsupported);

        let mut s = MemoryStore::new();
        s.insert(
            ".zmetadata",
            br#"{"zarr_consolidated_format":1,"metadata":{".zgroup":{"zarr_format":99}}}"#.to_vec(),
        );
        assert_eq!(open(&s).unwrap_err().kind(), ErrorKind::Unsupported);

        let mut s = MemoryStore::new();
        s.insert(
            ".zmetadata",
            br#"{"zarr_consolidated_format":1,"metadata":{".zgroup":{"zarr_format":2},".zarray":{"zarr_format":2,"shape":[2],"chunks":[2],"dtype":"<u1","compressor":null}}}"#.to_vec(),
        );
        assert_eq!(open(&s).unwrap_err().kind(), ErrorKind::InvalidMetadata);

        let mut s = MemoryStore::new();
        s.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":123}"#.to_vec(),
        );
        assert_eq!(open(&s).unwrap_err().kind(), ErrorKind::InvalidMetadata);

        let mut s = MemoryStore::new();
        s.insert("zarr.json", br#"[]"#.to_vec());
        assert_eq!(open(&s).unwrap_err().kind(), ErrorKind::InvalidMetadata);

        let mut s = MemoryStore::new();
        s.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group","attributes":[]}"#.to_vec(),
        );
        assert_eq!(open(&s).unwrap_err().kind(), ErrorKind::InvalidMetadata);

        let mut s = MemoryStore::new();
        s.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group"}"#.to_vec(),
        );
        s.insert(
            "sub/zarr.json",
            br#"{"zarr_format":99,"node_type":"group"}"#.to_vec(),
        );
        assert_eq!(open(&s).unwrap_err().kind(), ErrorKind::Unsupported);
    }
}
