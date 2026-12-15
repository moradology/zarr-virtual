//! Zarr hierarchy discovery (v2/v3, consolidated or walked).

use std::collections::{BTreeMap, BTreeSet};

use bytes::Bytes;
use serde_json::Value;

use crate::accounting::{BTREE_ENTRY_OVERHEAD, ParsedBudget, hierarchy_node_entry_bytes};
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
#[derive(Debug, Clone, PartialEq)]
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
    let v: Value = crate::json_lenient::from_slice(raw)?;
    validate_v2_group_value(&v)
}

fn v3_node_type<'a>(val: &'a Value, path: &str) -> Result<&'a str, Error> {
    check_zarr_format(val, 3)?;
    match val.get("node_type") {
        Some(Value::String(s)) => Ok(s.as_str()),
        None => Err(Error::invalid_metadata(format!(
            "v3 metadata is missing \"node_type\" at {path:?}"
        ))),
        Some(other) => Err(Error::invalid_metadata(format!(
            "unexpected v3 node_type {other} at {path:?}"
        ))),
    }
}

fn parse_v3_node(val: &Value, path: &str) -> Result<ZarrNode, Error> {
    match v3_node_type(val, path)? {
        "array" => Ok(ZarrNode::Array(ArrayMeta::from_v3_value(val)?)),
        "group" => {
            check_v3_group_extensions(val)?;
            let attributes = parse_v3_attributes(val)?;
            Ok(ZarrNode::Group(GroupMeta::new(attributes)))
        }
        other => Err(Error::invalid_metadata(format!(
            "unexpected v3 node_type {other:?} at {path:?}"
        ))),
    }
}

/// Shared node admission, deduplication, and `ReadLimits` budget tracker used across root,
/// consolidated, and recursive `walk_group` hierarchy opens.
struct HierarchyAccumulator<'a> {
    nodes: BTreeMap<String, ZarrNode>,
    meta_bytes: usize,
    parsed_budget: ParsedBudget,
    limits: &'a ReadLimits,
}

impl<'a> HierarchyAccumulator<'a> {
    fn new(limits: &'a ReadLimits) -> Self {
        Self {
            nodes: BTreeMap::new(),
            meta_bytes: 0,
            parsed_budget: ParsedBudget::new(
                "parsed metadata bytes",
                limits.max_parsed_metadata_bytes(),
            ),
            limits,
        }
    }

    fn contains(&self, path: &str) -> bool {
        self.nodes.contains_key(path)
    }

    fn charge_bytes(&mut self, added: usize) -> Result<(), Error> {
        let max_bytes = self.limits.max_hierarchy_metadata_bytes();
        self.meta_bytes = self.meta_bytes.saturating_add(added);
        if self.meta_bytes > max_bytes {
            return Err(Error::limit(
                "hierarchy metadata bytes",
                self.meta_bytes as u64,
                max_bytes as u64,
            ));
        }
        Ok(())
    }

    /// Admit a node at `path`, charging `1` node and `added_bytes` against `limits` if and only
    /// if `path` has not already been admitted. Returns `Ok(true)` if newly admitted, `Ok(false)`
    /// if already present (without double-charging).
    fn admit_with<F>(&mut self, path: String, added_bytes: usize, build: F) -> Result<bool, Error>
    where
        F: FnOnce() -> Result<ZarrNode, Error>,
    {
        if self.nodes.contains_key(&path) {
            return Ok(false);
        }
        let max_nodes = self.limits.max_hierarchy_nodes();
        if self.nodes.len() >= max_nodes {
            return Err(Error::limit(
                "hierarchy node count",
                self.nodes.len() as u64 + 1,
                max_nodes as u64,
            ));
        }
        self.charge_bytes(added_bytes)?;
        if self.nodes.is_empty() {
            self.parsed_budget
                .try_charge(std::mem::size_of::<ZarrHierarchy>())?;
        }
        let node = build()?;
        let entry_bytes = hierarchy_node_entry_bytes(path.capacity(), &node);
        self.parsed_budget.try_charge_opt(entry_bytes)?;
        self.nodes.insert(path, node);
        Ok(true)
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
fn is_metadata_name(version: ZarrVersion, name: &str) -> bool {
    match version {
        ZarrVersion::V2 => matches!(name, ".zgroup" | ".zarray" | ".zattrs" | ".zmetadata"),
        ZarrVersion::V3 => name == "zarr.json",
    }
}

async fn fetch<S: Store + ?Sized>(
    store: &S,
    key: &str,
    limits: &ReadLimits,
) -> Result<Option<Bytes>, Error> {
    let max_bytes = limits.max_hierarchy_metadata_bytes();
    let cap = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    let Some(res) = store
        .get(key, GetOptions::default().with_max_bytes(cap))
        .await?
    else {
        return Ok(None);
    };
    if res.bytes.len() > max_bytes {
        return Err(Error::limit(
            "hierarchy metadata bytes",
            res.bytes.len() as u64,
            max_bytes as u64,
        )
        .with_key(key));
    }
    Ok(Some(res.bytes))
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

    fn root_array_of(version: ZarrVersion, nodes: BTreeMap<String, ZarrNode>) -> Self {
        Self {
            version,
            discovery: Discovery::RootArray,
            nodes,
            unlistable: BTreeSet::new(),
        }
    }

    /// Open a Zarr store by inspecting its root metadata keys.
    ///
    /// Probes, in order: `zarr.json` (v3; inline consolidated metadata opens in one read),
    /// `.zmetadata` (v2 consolidated), `.zgroup` (v2 group, walked), `.zarray` (v2 root array).
    /// All open paths obey [`ReadLimits::max_hierarchy_nodes`] and
    /// [`ReadLimits::max_hierarchy_metadata_bytes`].
    pub async fn open<S: Store + ?Sized>(store: &S, limits: &ReadLimits) -> Result<Self, Error> {
        if let Some(raw) = fetch(store, "zarr.json", limits).await? {
            let root: Value = crate::json_lenient::from_slice(&raw)?;
            return Self::open_v3(store, &root, raw.len(), limits).await;
        }
        if let Some(raw) = fetch(store, ".zmetadata", limits).await? {
            return Self::open_v2_consolidated(&raw, limits);
        }
        let zgroup = fetch(store, ".zgroup", limits).await?;
        let zarray = fetch(store, ".zarray", limits).await?;
        if zgroup.is_some() && zarray.is_some() {
            return Err(Error::invalid_metadata(
                "conflicting .zgroup and .zarray metadata at \"\"",
            ));
        }
        if let Some(raw) = zgroup {
            let zattrs = fetch(store, ".zattrs", limits).await?;
            let root_bytes = raw
                .len()
                .saturating_add(zattrs.as_ref().map_or(0, Bytes::len));
            let mut acc = HierarchyAccumulator::new(limits);
            acc.admit_with(String::new(), root_bytes, || {
                validate_v2_group(&raw)?;
                let attrs = match &zattrs {
                    Some(bytes) => {
                        let v: Value = crate::json_lenient::from_slice(bytes)?;
                        parse_v2_zattrs(Some(&v))?
                    }
                    None => BTreeMap::new(),
                };
                Ok(ZarrNode::Group(GroupMeta::new(attrs)))
            })?;
            let unlistable = walk_group(store, ZarrVersion::V2, &mut acc).await?;
            return Ok(Self::walked(ZarrVersion::V2, acc.nodes, unlistable));
        }
        if let Some(raw) = zarray {
            let zattrs = fetch(store, ".zattrs", limits).await?;
            let root_bytes = raw
                .len()
                .saturating_add(zattrs.as_ref().map_or(0, Bytes::len));
            let mut acc = HierarchyAccumulator::new(limits);
            acc.admit_with(String::new(), root_bytes, || {
                Ok(ZarrNode::Array(ArrayMeta::from_v2(
                    &raw,
                    zattrs.as_deref(),
                )?))
            })?;
            return Ok(Self::root_array_of(ZarrVersion::V2, acc.nodes));
        }
        Err(not_a_zarr_store("zarr.json, .zmetadata, .zgroup, .zarray"))
    }

    /// A consolidated v2 hierarchy from `.zmetadata` bytes.
    fn open_v2_consolidated(raw: &[u8], limits: &ReadLimits) -> Result<Self, Error> {
        let cons: Value = crate::json_lenient::from_slice(raw)?;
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
        Self::from_v2_meta_entries(
            meta_map.iter().map(|(k, v)| (k.as_str(), v)),
            raw.len(),
            limits,
        )
    }

    async fn open_v3<S: Store + ?Sized>(
        store: &S,
        root_val: &Value,
        root_bytes: usize,
        limits: &ReadLimits,
    ) -> Result<Self, Error> {
        let mut acc = HierarchyAccumulator::new(limits);
        let mut is_root_array = false;
        acc.admit_with(String::new(), root_bytes, || {
            let node = parse_v3_node(root_val, "")?;
            is_root_array = matches!(node, ZarrNode::Array(_));
            Ok(node)
        })?;
        if is_root_array {
            return Ok(Self::root_array_of(ZarrVersion::V3, acc.nodes));
        }
        if let Some(cons) = root_val.get("consolidated_metadata")
            && cons.get("kind").and_then(Value::as_str) == Some("inline")
            && let Some(meta_map) = cons.get("metadata").and_then(Value::as_object)
        {
            for (raw_path, entry) in meta_map {
                let path = normalize_path(raw_path).to_string();
                if path.is_empty() {
                    continue;
                }
                acc.admit_with(path, 0, || parse_v3_node(entry, raw_path))?;
            }
            return Ok(Self {
                version: ZarrVersion::V3,
                discovery: Discovery::Consolidated,
                nodes: acc.nodes,
                unlistable: BTreeSet::new(),
            });
        }
        let unlistable = walk_group(store, ZarrVersion::V3, &mut acc).await?;
        Ok(Self::walked(ZarrVersion::V3, acc.nodes, unlistable))
    }

    /// A consolidated v2 hierarchy from `(path_key, json_value)` metadata entries (`.zgroup`,
    /// `.zarray`, `.zattrs`). Shared by `.zmetadata` and Kerchunk manifests.
    pub(crate) fn from_v2_meta_entries<'a, I>(
        entries: I,
        initial_bytes: usize,
        limits: &ReadLimits,
    ) -> Result<Self, Error>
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
        let mut acc = HierarchyAccumulator::new(limits);
        acc.charge_bytes(initial_bytes)?;
        for (path, zgroup) in &zgroups {
            acc.admit_with(path.clone(), 0, || {
                validate_v2_group_value(zgroup)?;
                let attributes = parse_v2_zattrs(zattrs.get(path).copied())?;
                Ok(ZarrNode::Group(GroupMeta::new(attributes)))
            })?;
        }
        for (path, zarray) in zarrays {
            if zgroups.contains_key(&path) {
                return Err(Error::invalid_metadata(format!(
                    "conflicting .zgroup and .zarray metadata at {path:?}"
                )));
            }
            let zattr = zattrs.get(&path).copied();
            acc.admit_with(path, 0, || {
                let meta = ArrayMeta::from_v2_value(zarray, zattr)?;
                Ok(ZarrNode::Array(meta))
            })?;
        }
        if acc.nodes.is_empty() {
            return Err(not_a_zarr_store("consolidated .zgroup / .zarray entries"));
        }
        Ok(Self {
            version: ZarrVersion::V2,
            discovery: Discovery::Consolidated,
            nodes: acc.nodes,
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

    /// Estimated bytes retained in memory by this hierarchy (all nodes, paths, attributes, and
    /// unlistable group paths).
    pub fn retained_bytes(&self) -> usize {
        let mut total = std::mem::size_of::<Self>();
        for (path, node) in &self.nodes {
            let entry = hierarchy_node_entry_bytes(path.capacity(), node).unwrap_or(usize::MAX);
            total = total.saturating_add(entry);
        }
        let unlist_fixed = std::mem::size_of::<String>().saturating_add(BTREE_ENTRY_OVERHEAD);
        for u in &self.unlistable {
            total = total
                .saturating_add(unlist_fixed)
                .saturating_add(u.capacity());
        }
        total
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

    /// Every array in the hierarchy as an [`ArrayRef`], in sorted path order.
    pub fn arrays(&self) -> impl Iterator<Item = ArrayRef<'_>> {
        self.nodes.iter().filter_map(|(p, n)| match n {
            ZarrNode::Array(meta) => Some(ArrayRef {
                path: p.as_str(),
                meta,
            }),
            ZarrNode::Group(_) => None,
        })
    }

    /// Store key of chunk `coords` of the array at `path`; see [`ArrayRef::chunk_key`].
    ///
    /// [`ErrorKind::InvalidInput`] if there is no array at `path`, or `coords` has the wrong rank
    /// or lies outside the chunk grid.
    ///
    /// ```
    /// # use zarr_virtual::{MemoryStore, ReadLimits, ZarrHierarchy};
    /// # futures_executor::block_on(async {
    /// let mem = MemoryStore::from([
    ///     (".zgroup", &br#"{"zarr_format":2}"#[..]),
    ///     ("t/.zarray", &br#"{"zarr_format":2,"shape":[4,4],"chunks":[2,2],"dtype":"<i4","compressor":null}"#[..]),
    /// ]);
    /// let h = ZarrHierarchy::open(&mem, &ReadLimits::default()).await?;
    /// assert_eq!(h.chunk_key("t", &[1, 0])?, "t/1.0");
    /// assert!(h.chunk_key("t", &[2, 0]).is_err()); // outside the 2x2 chunk grid
    /// assert!(h.chunk_key("t", &[0]).is_err()); // wrong rank
    /// # Ok::<(), zarr_virtual::Error>(())
    /// # }).unwrap();
    /// ```
    pub fn chunk_key(&self, path: &str, coords: &[usize]) -> Result<String, Error> {
        let array = self.array_ref(path).ok_or_else(|| {
            Error::invalid_input(format!("no array at path {:?}", normalize_path(path)))
        })?;
        array.chunk_key(coords)
    }

    /// Borrow an array together with its normalized path.
    pub fn array_ref(&self, path: &str) -> Option<ArrayRef<'_>> {
        let (path, node) = self.nodes.get_key_value(normalize_path(path))?;
        match node {
            ZarrNode::Array(meta) => Some(ArrayRef {
                path: path.as_str(),
                meta,
            }),
            ZarrNode::Group(_) => None,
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

/// A borrowed array node: its path plus [`ArrayMeta`] (which it derefs to).
///
/// Obtained from [`ZarrHierarchy::arrays`].
#[derive(Debug, Clone, Copy)]
pub struct ArrayRef<'a> {
    path: &'a str,
    meta: &'a ArrayMeta,
}

impl<'a> ArrayRef<'a> {
    /// Normalized path of the array (`""` for a root array).
    pub fn path(&self) -> &'a str {
        self.path
    }

    /// The array metadata, with the borrow's full lifetime.
    pub fn meta(&self) -> &'a ArrayMeta {
        self.meta
    }

    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.meta.rank()
    }

    /// Full store key (`<path>/<encoded chunk key>`, or just the encoded key for a root array) of
    /// the chunk at grid position `coords`.
    ///
    /// Returns [`ErrorKind::InvalidInput`] if `coords.len()` differs from the array rank, or any
    /// `coords[i]` is not below the chunk-grid size `ceil(shape[i] / chunk_shape[i])`.
    pub fn chunk_key(&self, coords: &[usize]) -> Result<String, Error> {
        self.validate_rank(coords.len())?;
        let index: Vec<_> = coords.iter().map(|&c| c as u64).collect();
        self.validate_bounds(&index)?;
        Ok(self.key_unchecked(&index))
    }

    pub(crate) fn key_unchecked(&self, index: &[u64]) -> String {
        join_path(self.path, &self.meta.chunk_key.key(index))
    }

    pub(crate) fn validate_rank(&self, rank: usize) -> Result<(), Error> {
        let meta = self.meta;
        if rank != meta.shape.len() {
            return Err(Error::invalid_input(format!(
                "chunk coordinates have rank {} but array {:?} has rank {}",
                rank,
                self.path,
                meta.shape.len()
            )));
        }
        Ok(())
    }

    pub(crate) fn validate_bounds(&self, coords: &[u64]) -> Result<(), Error> {
        debug_assert_eq!(coords.len(), self.rank());
        let meta = self.meta;
        for (axis, ((&c, &dim), &chunk)) in coords
            .iter()
            .zip(&meta.shape)
            .zip(&meta.chunk_shape)
            .enumerate()
        {
            // `chunk_shape` entries are validated positive at parse time.
            let grid = dim.div_ceil(chunk);
            if c >= grid {
                return Err(Error::invalid_input(format!(
                    "chunk index {c} on axis {axis} is outside the chunk grid (size {grid}) of array {:?}",
                    self.path
                )));
            }
        }
        Ok(())
    }
}

impl std::ops::Deref for ArrayRef<'_> {
    type Target = ArrayMeta;

    fn deref(&self) -> &ArrayMeta {
        self.meta
    }
}

async fn walk_group<S: Store + ?Sized>(
    store: &S,
    version: ZarrVersion,
    acc: &mut HierarchyAccumulator<'_>,
) -> Result<BTreeSet<String>, Error> {
    let mut unlistable = BTreeSet::new();
    let mut stack = vec![String::new()];
    let mut visited = BTreeSet::from([String::new()]);

    while let Some(dir) = stack.pop() {
        let Some(children) = store.list_dir(&dir).await? else {
            let path = normalize_path(&dir).to_string();
            if !unlistable.contains(&path) {
                let entry = std::mem::size_of::<String>()
                    .checked_add(BTREE_ENTRY_OVERHEAD)
                    .and_then(|n| n.checked_add(path.capacity()));
                acc.parsed_budget.try_charge_opt(entry)?;
                unlistable.insert(path);
            }
            continue;
        };
        for child in children {
            if is_metadata_name(version, &child) {
                continue;
            }
            let child_path = join_path(&dir, &child);
            if child_path == dir || !visited.insert(child_path.clone()) || acc.contains(&child_path)
            {
                continue;
            }
            match version {
                ZarrVersion::V3 => {
                    let Some(raw) =
                        fetch(store, &join_path(&child_path, "zarr.json"), acc.limits).await?
                    else {
                        continue;
                    };
                    let mut is_group = false;
                    let admitted = acc.admit_with(child_path.clone(), raw.len(), || {
                        let val: Value = crate::json_lenient::from_slice(&raw)?;
                        let node = parse_v3_node(&val, &child_path)?;
                        is_group = matches!(node, ZarrNode::Group(_));
                        Ok(node)
                    })?;
                    if admitted && is_group {
                        stack.push(child_path);
                    }
                }
                ZarrVersion::V2 => {
                    let zarray =
                        fetch(store, &join_path(&child_path, ".zarray"), acc.limits).await?;
                    let zgroup =
                        fetch(store, &join_path(&child_path, ".zgroup"), acc.limits).await?;
                    if zarray.is_some() && zgroup.is_some() {
                        return Err(Error::invalid_metadata(format!(
                            "conflicting .zgroup and .zarray metadata at {child_path:?}"
                        )));
                    }
                    let Some(raw) = zarray.as_ref().or(zgroup.as_ref()) else {
                        continue;
                    };
                    let zattrs =
                        fetch(store, &join_path(&child_path, ".zattrs"), acc.limits).await?;
                    let added_bytes = raw
                        .len()
                        .saturating_add(zattrs.as_ref().map_or(0, Bytes::len));
                    let is_group = zarray.is_none();
                    let admitted = acc.admit_with(child_path.clone(), added_bytes, || {
                        if !is_group {
                            let meta = ArrayMeta::from_v2(raw, zattrs.as_deref())?;
                            Ok(ZarrNode::Array(meta))
                        } else {
                            validate_v2_group(raw)?;
                            let attributes = match &zattrs {
                                Some(b) => {
                                    let v: Value = crate::json_lenient::from_slice(b)?;
                                    parse_v2_zattrs(Some(&v))?
                                }
                                None => BTreeMap::new(),
                            };
                            Ok(ZarrNode::Group(GroupMeta::new(attributes)))
                        }
                    })?;
                    if admitted && is_group {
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

    #[test]
    fn v3_walk_keeps_children_named_after_v2_metadata() {
        let mut mem = MemoryStore::new();
        mem.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group"}"#.to_vec(),
        );
        for name in [".zattrs", ".zarray", ".zgroup", ".zmetadata"] {
            mem.insert(format!("{name}/zarr.json"), v3_array(&[2], &[1], "/"));
        }
        let h = open(&mem).unwrap();
        assert_eq!(
            h.array_paths().collect::<Vec<_>>(),
            [".zarray", ".zattrs", ".zgroup", ".zmetadata"]
        );
    }

    fn v3_array(shape: &[u64], chunks: &[u64], sep: &str) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": shape, "data_type": "uint8",
            "fill_value": 0,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunks}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": sep}}
        }))
        .unwrap()
    }

    #[test]
    fn checked_chunk_keys_v2_and_v3() {
        let mem = MemoryStore::from([
            (".zgroup", br#"{"zarr_format":2}"#.to_vec()),
            ("a/.zgroup", br#"{"zarr_format":2}"#.to_vec()),
            (
                "a/t/.zarray",
                br#"{"zarr_format":2,"shape":[5,4],"chunks":[2,2],"dtype":"<i4","compressor":null}"#
                    .to_vec(),
            ),
        ]);
        let h = open(&mem).unwrap();
        let arr = h.arrays().next().unwrap();
        assert_eq!((arr.path(), arr.rank()), ("a/t", 2));
        assert_eq!(arr.shape, vec![5, 4]); // Deref to ArrayMeta
        assert_eq!(arr.chunk_key(&[2, 1]).unwrap(), "a/t/2.1"); // last (partial) chunk row
        assert_eq!(h.chunk_key("/a/t/", &[0, 0]).unwrap(), "a/t/0.0");
        for bad in [&[3usize, 0][..], &[0, 2], &[0], &[0, 0, 0]] {
            assert_eq!(
                arr.chunk_key(bad).unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
        }
        assert_eq!(
            h.chunk_key("nope", &[0, 0]).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            h.chunk_key("a", &[]).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );

        let mem = MemoryStore::from([
            (
                "zarr.json",
                br#"{"zarr_format":3,"node_type":"group"}"#.to_vec(),
            ),
            ("x/zarr.json", v3_array(&[4, 4], &[2, 2], "/")),
            ("dot/zarr.json", v3_array(&[4], &[2], ".")),
        ]);
        let h = open(&mem).unwrap();
        assert_eq!(h.chunk_key("x", &[1, 1]).unwrap(), "x/c/1/1");
        assert_eq!(h.chunk_key("dot", &[1]).unwrap(), "dot/c.1");
        assert!(h.chunk_key("x", &[2, 0]).is_err());
        assert_eq!(
            h.arrays().map(|a| a.path()).collect::<Vec<_>>(),
            ["dot", "x"]
        );
    }

    #[test]
    fn root_array_chunk_key_has_no_leading_slash() {
        let mem = MemoryStore::from([("zarr.json", v3_array(&[4], &[2], "/"))]);
        let h = open(&mem).unwrap();
        assert_eq!(h.chunk_key("", &[1]).unwrap(), "c/1");
        let mem = MemoryStore::from([(
            ".zarray",
            br#"{"zarr_format":2,"shape":[4],"chunks":[2],"dtype":"<i4","compressor":null}"#
                .to_vec(),
        )]);
        assert_eq!(open(&mem).unwrap().chunk_key("", &[1]).unwrap(), "1");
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

    #[test]
    fn enforces_limits_across_consolidated_root_array_and_unbounded_store() {
        // 1. Custom store that ignores GetOptions::max_bytes is still bounded by fetch().
        #[derive(Debug)]
        struct IgnoresMaxBytes(MemoryStore);
        impl Store for IgnoresMaxBytes {
            fn get<'a>(
                &'a self,
                key: &'a str,
                _opts: GetOptions<'a>,
            ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
                self.0.get(key, GetOptions::default())
            }
            fn origin(&self) -> Origin {
                Origin::Local
            }
        }
        let mut mem = MemoryStore::new();
        mem.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group"}"#.to_vec(),
        );
        let tight = ReadLimits::default().with_max_hierarchy_metadata_bytes(8);
        assert_eq!(
            block_on(ZarrHierarchy::open(&IgnoresMaxBytes(mem), &tight))
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded
        );

        // 2. Consolidated v3 enforces max_hierarchy_nodes and does not double-charge duplicate paths.
        let mut v3_cons = MemoryStore::new();
        v3_cons.insert(
            "zarr.json",
            serde_json::to_vec(&serde_json::json!({
                "zarr_format": 3,
                "node_type": "group",
                "consolidated_metadata": {
                    "kind": "inline",
                    "metadata": {
                        "a": {"zarr_format": 3, "node_type": "group"},
                        "/a/": {"zarr_format": 3, "node_type": "group"},
                        "b": {"zarr_format": 3, "node_type": "group"}
                    }
                }
            }))
            .unwrap(),
        );
        let cap2 = ReadLimits::default().with_max_hierarchy_nodes(2);
        assert_eq!(
            block_on(ZarrHierarchy::open(&v3_cons, &cap2))
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded
        );
        // Root + "a" + "b" = 3 unique nodes; "/a/" must not charge a 4th node.
        let cap3 = ReadLimits::default().with_max_hierarchy_nodes(3);
        assert_eq!(
            block_on(ZarrHierarchy::open(&v3_cons, &cap3))
                .unwrap()
                .nodes()
                .len(),
            3
        );

        // 3. Root v2 and v3 arrays enforce max_hierarchy_nodes(0) and metadata bytes.
        let mut v2_root_arr = MemoryStore::new();
        v2_root_arr.insert(
            ".zarray",
            br#"{"zarr_format":2,"shape":[2],"chunks":[2],"dtype":"<u1","compressor":null}"#
                .to_vec(),
        );
        v2_root_arr.insert(".zattrs", br#"{"k":"v"}"#.to_vec());
        let cap0 = ReadLimits::default().with_max_hierarchy_nodes(0);
        assert_eq!(
            block_on(ZarrHierarchy::open(&v2_root_arr, &cap0))
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded
        );
        // Combined .zarray (76 bytes) + .zattrs (9 bytes) = 85 bytes > 80 bytes.
        let tight_arr = ReadLimits::default().with_max_hierarchy_metadata_bytes(80);
        assert_eq!(
            block_on(ZarrHierarchy::open(&v2_root_arr, &tight_arr))
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded
        );

        let mut v3_root_arr = MemoryStore::new();
        v3_root_arr.insert(
            "zarr.json",
            serde_json::to_vec(&serde_json::json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2],
                "data_type": "uint8",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": 0,
                "codecs": [{"name": "bytes"}]
            }))
            .unwrap(),
        );
        assert_eq!(
            block_on(ZarrHierarchy::open(&v3_root_arr, &cap0))
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded
        );
    }

    #[test]
    fn walk_group_deduplicates_self_loops_and_duplicate_children() {
        #[derive(Debug)]
        struct CyclicListStore(MemoryStore);
        impl Store for CyclicListStore {
            fn get<'a>(
                &'a self,
                key: &'a str,
                opts: GetOptions<'a>,
            ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
                self.0.get(key, opts)
            }
            fn list_dir<'a>(
                &'a self,
                prefix: &'a str,
            ) -> impl Future<Output = Result<Option<Vec<String>>, Error>> + MaybeSend {
                let entries = match prefix.trim_matches('/') {
                    "" => vec![
                        String::new(),
                        "/".into(),
                        "sub".into(),
                        "sub".into(),
                        "sub/".into(),
                    ],
                    "sub" => vec![String::new(), "/".into()],
                    _ => Vec::new(),
                };
                std::future::ready(Ok(Some(entries)))
            }
            fn origin(&self) -> Origin {
                Origin::Local
            }
        }
        let mut mem = MemoryStore::new();
        mem.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group"}"#.to_vec(),
        );
        mem.insert(
            "sub/zarr.json",
            br#"{"zarr_format":3,"node_type":"group"}"#.to_vec(),
        );
        // Exact budget for 2 nodes and 2 * 37 = 74 bytes: duplicates must not double-charge.
        let exact = ReadLimits::default()
            .with_max_hierarchy_nodes(2)
            .with_max_hierarchy_metadata_bytes(74);
        let h = block_on(ZarrHierarchy::open(&CyclicListStore(mem), &exact)).unwrap();
        assert_eq!(h.nodes().len(), 2);
    }

    #[test]
    fn rejects_v2_zgroup_zarray_conflicts_and_missing_v3_node_type_consistently() {
        let v2_arr =
            br#"{"zarr_format":2,"shape":[2],"chunks":[2],"dtype":"<u1","compressor":null}"#;
        // Walked root conflict
        let mut root_conflict = MemoryStore::new();
        root_conflict.insert(".zgroup", br#"{"zarr_format":2}"#.to_vec());
        root_conflict.insert(".zarray", v2_arr.to_vec());
        assert_eq!(
            open(&root_conflict).unwrap_err().kind(),
            ErrorKind::InvalidMetadata
        );

        // Walked child conflict
        let mut child_conflict = MemoryStore::new();
        child_conflict.insert(".zgroup", br#"{"zarr_format":2}"#.to_vec());
        child_conflict.insert("x/.zgroup", br#"{"zarr_format":2}"#.to_vec());
        child_conflict.insert("x/.zarray", v2_arr.to_vec());
        assert_eq!(
            open(&child_conflict).unwrap_err().kind(),
            ErrorKind::InvalidMetadata
        );

        // Missing v3 node_type at root, consolidated child, and walked child
        let mut v3_root_missing = MemoryStore::new();
        v3_root_missing.insert("zarr.json", br#"{"zarr_format":3}"#.to_vec());
        assert_eq!(
            open(&v3_root_missing).unwrap_err().kind(),
            ErrorKind::InvalidMetadata
        );

        let mut v3_cons_missing = MemoryStore::new();
        v3_cons_missing.insert(
            "zarr.json",
            serde_json::to_vec(&serde_json::json!({
                "zarr_format": 3,
                "node_type": "group",
                "consolidated_metadata": {
                    "kind": "inline",
                    "metadata": { "sub": { "zarr_format": 3 } }
                }
            }))
            .unwrap(),
        );
        assert_eq!(
            open(&v3_cons_missing).unwrap_err().kind(),
            ErrorKind::InvalidMetadata
        );

        let mut v3_walk_missing = MemoryStore::new();
        v3_walk_missing.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group"}"#.to_vec(),
        );
        v3_walk_missing.insert("sub/zarr.json", br#"{"zarr_format":3}"#.to_vec());
        assert_eq!(
            open(&v3_walk_missing).unwrap_err().kind(),
            ErrorKind::InvalidMetadata
        );
    }

    // zarr-virtual#83: bare `NaN` / `Infinity` / `-Infinity`, as zarr-python writes them.
    #[test]
    fn non_finite_attribute_tokens_open_in_every_layout() {
        use serde_json::json;
        let attrs = "{\n  \"valid_range\": [\n    NaN,\n    Infinity,\n    -Infinity\n  ],\n  \"s\": \"NaN\"\n}";
        let want = json!({"valid_range": ["NaN", "Infinity", "-Infinity"], "s": "NaN"});
        let v2_array = r#"{"zarr_format":2,"shape":[2],"chunks":[2],"dtype":"<f8","compressor":null,"fill_value":"NaN","order":"C","filters":null}"#;
        let v3_array = format!(
            r#"{{"zarr_format":3,"node_type":"array","shape":[2],"data_type":"float64","chunk_grid":{{"name":"regular","configuration":{{"chunk_shape":[2]}}}},"chunk_key_encoding":{{"name":"default"}},"fill_value":"NaN","codecs":[{{"name":"bytes"}}],"attributes":{attrs}}}"#
        );
        let check = |h: &ZarrHierarchy| {
            assert_eq!(json!(h.group("").unwrap().attributes), want);
            assert_eq!(json!(h.group("g").unwrap().attributes), want);
            let t = h.array("g/t").unwrap();
            assert_eq!(json!(t.attributes), want);
            assert_eq!(t.fill_value, Some(json!("NaN")));
        };

        // v2, walked.
        let mut v2 = MemoryStore::new();
        for dir in ["", "g/"] {
            v2.insert(format!("{dir}.zgroup"), br#"{"zarr_format":2}"#.to_vec());
            v2.insert(format!("{dir}.zattrs"), attrs.as_bytes().to_vec());
        }
        v2.insert("g/t/.zarray", v2_array.as_bytes().to_vec());
        v2.insert("g/t/.zattrs", attrs.as_bytes().to_vec());
        check(&open(&v2).unwrap());

        // v2, consolidated: the whole `.zmetadata` document holds the tokens.
        let mut cons = MemoryStore::new();
        cons.insert(
            ".zmetadata",
            format!(
                r#"{{"metadata":{{".zgroup":{{"zarr_format":2}},".zattrs":{attrs},"g/.zgroup":{{"zarr_format":2}},"g/.zattrs":{attrs},"g/t/.zarray":{v2_array},"g/t/.zattrs":{attrs}}},"zarr_consolidated_format":1}}"#
            )
            .into_bytes(),
        );
        check(&open(&cons).unwrap());

        // v3, walked, and v3 with inline consolidated metadata.
        let v3_group = format!(r#"{{"zarr_format":3,"node_type":"group","attributes":{attrs}}}"#);
        let mut v3 = MemoryStore::new();
        v3.insert("zarr.json", v3_group.clone().into_bytes());
        v3.insert("g/zarr.json", v3_group.clone().into_bytes());
        v3.insert("g/t/zarr.json", v3_array.clone().into_bytes());
        check(&open(&v3).unwrap());
        let mut v3_cons = MemoryStore::new();
        v3_cons.insert(
            "zarr.json",
            format!(
                r#"{{"attributes":{attrs},"zarr_format":3,"consolidated_metadata":{{"kind":"inline","must_understand":false,"metadata":{{"g":{v3_group},"g/t":{v3_array}}}}},"node_type":"group"}}"#
            )
            .into_bytes(),
        );
        check(&open(&v3_cons).unwrap());

        // The public parsers too.
        let a = ArrayMeta::from_v3(v3_array.as_bytes()).unwrap();
        assert_eq!(json!(a.attributes), want);
        let a = ArrayMeta::from_v2(v2_array.as_bytes(), Some(attrs.as_bytes())).unwrap();
        assert_eq!(json!(a.attributes), want);
        let bare_fill = v2_array.replace(r#""fill_value":"NaN""#, r#""fill_value":-Infinity"#);
        let a = ArrayMeta::from_v2(bare_fill.as_bytes(), None).unwrap();
        assert_eq!(a.fill_value, Some(json!("-Infinity")));
    }

    #[test]
    fn near_miss_non_finite_tokens_are_still_invalid_metadata() {
        for bad in [
            r#"{"a":nan}"#,
            r#"{"a":NaNfoo}"#,
            r#"{"a":Infinity1}"#,
            r#"{"a":+Infinity}"#,
            r#"{"a":-NaN}"#,
            r#"{"a":inf}"#,
            r#"{NaN:1}"#,
            r#"{"a":NaN,}"#,
            r#"{"a":[NaN Infinity]}"#,
            r#"{"a":NaN} trailing"#,
        ] {
            let mut v2 = MemoryStore::new();
            v2.insert(".zgroup", br#"{"zarr_format":2}"#.to_vec());
            v2.insert(".zattrs", bad.as_bytes().to_vec());
            assert_eq!(
                open(&v2).unwrap_err().kind(),
                ErrorKind::InvalidMetadata,
                "v2 {bad}"
            );

            let mut v3 = MemoryStore::new();
            v3.insert(
                "zarr.json",
                format!(r#"{{"zarr_format":3,"node_type":"group","attributes":{bad}}}"#)
                    .into_bytes(),
            );
            assert_eq!(
                open(&v3).unwrap_err().kind(),
                ErrorKind::InvalidMetadata,
                "v3 {bad}"
            );
            assert!(ArrayMeta::from_v2(bad.as_bytes(), None).is_err(), "{bad}");
        }
        // A token is a value like any other: it cannot stand in for structure.
        for bad in [
            r#"{"zarr_format":NaN}"#,
            r#"NaN"#,
            r#"{"zarr_format":2,"shape":[Infinity],"chunks":[1],"dtype":"|u1","compressor":null}"#,
        ] {
            let mut v2 = MemoryStore::new();
            v2.insert(".zarray", bad.as_bytes().to_vec());
            assert_eq!(
                open(&v2).unwrap_err().kind(),
                ErrorKind::InvalidMetadata,
                "{bad}"
            );
        }
    }

    #[test]
    fn retained_bytes_and_parsed_metadata_budget_are_enforced() {
        let mut small = MemoryStore::new();
        small.insert(".zgroup", br#"{"zarr_format":2}"#.to_vec());
        small.insert(
            "a/.zarray",
            br#"{"zarr_format":2,"shape":[4],"chunks":[2],"dtype":"|u1","compressor":null,"fill_value":0}"#.to_vec(),
        );
        let h_small = block_on(ZarrHierarchy::open(&small, &ReadLimits::default())).unwrap();
        let small_bytes = h_small.retained_bytes();
        assert!(small_bytes >= std::mem::size_of::<ZarrHierarchy>());

        let mut larger = small.clone();
        larger.insert(
            "a/.zattrs",
            format!(r#"{{"note":"{}"}}"#, "x".repeat(4096)).into_bytes(),
        );
        let h_larger = block_on(ZarrHierarchy::open(&larger, &ReadLimits::default())).unwrap();
        assert!(h_larger.retained_bytes() >= small_bytes + 4096);

        // Tight parsed-metadata budget rejects the larger hierarchy with LimitExceeded.
        let tight = ReadLimits::default().with_max_parsed_metadata_bytes(Some(small_bytes + 512));
        let err = block_on(ZarrHierarchy::open(&larger, &tight)).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err:?}");

        // The smaller hierarchy fits within the same budget.
        assert!(block_on(ZarrHierarchy::open(&small, &tight)).is_ok());
    }
}
