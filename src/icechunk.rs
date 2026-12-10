//! Pure-Rust, `#![forbid(unsafe_code)]` Icechunk repository reader (spec `v1` & `v2`).
//!
//! Reads versioned Icechunk Zarr v3 repositories (branch / tag / snapshot refs) directly over a
//! [`ZarrStore`], without the heavy `icechunk` engine crate (`object_store`, `aws-sdk-*`) or an
//! Arrow/FlexBuffers runtime:
//!
//! - Parses Icechunk's 39-byte binary file header (`ICE🧊CHUNK` magic + spec version + file type +
//!   Zstd compression) and decodes `Snapshot`, `Manifest`, and v2 `Repo` FlatBuffer tables with
//!   strictly bounds-checked safe Rust slice access.
//! - Resolves mutable branch tips (`refs/branch.<name>/ref.json` or the lexicographically first
//!   sequence file via [`ZarrStore::list_prefix_objects`]), tags (`refs/tag.<name>/ref.json`),
//!   pinned snapshot IDs (`snapshots/<id>`), and v2 consolidated `repo` objects.
//! - Lazily fetches and caches only the `manifests/<id>` objects whose `ManifestRef` coordinate
//!   extents overlap requested chunk keys, routing inline payloads, native `chunks/<id>` byte
//!   ranges, and external virtual chunks through [`VirtualChunkResolver`] while enforcing the
//!   repository's `virtual_chunk_containers`, [`VirtualStoreConfig::allowed_url_prefixes`], and
//!   remote-to-local SSRF blocks.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::Read as _;
use std::sync::{Arc, Mutex};

type IcechunkMap<K, V> = HashMap<K, V>;

use serde_json::{Map, Value};

use crate::config::VirtualStoreConfig;
use crate::error::VirtualStoreError;
use crate::flatbuffers::{FbError, FbTable, read_u32_le, read_u64_le};
use crate::hierarchy::{ZarrHierarchy, ZarrNode};
use crate::meta::{ArrayMeta, GroupMeta};
use crate::policy::authorize_endpoint;
use crate::store::{BoxFuture, ChunkLocation, VirtualChunkResolver, ZarrStore};
use crate::virtual_store::{
    ChunkTarget, check_external_range_batch, fetch_target_get, is_allowed_by_prefixes,
};

pub(crate) const ICECHUNK_MAGIC: &[u8] = "ICE\u{1f9ca}CHUNK".as_bytes(); // 12 bytes
pub(crate) const IMPL_NAME_LEN: usize = 24;
pub(crate) const HEADER_LEN: usize = ICECHUNK_MAGIC.len() + IMPL_NAME_LEN + 3; // 39 bytes

pub(crate) const FILE_TYPE_SNAPSHOT: u8 = 1;
pub(crate) const FILE_TYPE_MANIFEST: u8 = 2;
pub(crate) const FILE_TYPE_REPO: u8 = 6;

pub(crate) const COMP_NONE: u8 = 0;
pub(crate) const COMP_ZSTD: u8 = 1;

const CROCKFORD: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";

/// Reference target inside an Icechunk repository.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum IcechunkRef {
    /// The repository's default branch (`main`).
    Default,
    /// The tip of the named branch.
    Branch(String),
    /// The snapshot the named tag points at.
    Tag(String),
    /// An explicit Crockford-Base32 snapshot id.
    Snapshot(String),
}

impl IcechunkRef {
    /// Parse and validate `(snapshot, branch, tag)` query parameters, rejecting mutually
    /// exclusive combinations or unsafe ref tokens with [`VirtualStoreError::InvalidRef`].
    pub fn from_parts(
        snapshot: Option<&str>,
        branch: Option<&str>,
        tag: Option<&str>,
    ) -> Result<Self, VirtualStoreError> {
        let count = usize::from(snapshot.is_some())
            + usize::from(branch.is_some())
            + usize::from(tag.is_some());
        if count > 1 {
            return Err(VirtualStoreError::InvalidRef {
                detail: "specify at most one of 'snapshot', 'branch', or 'tag'".into(),
            });
        }
        if let Some(s) = snapshot {
            validate_ref_token("snapshot", s)?;
            return Ok(Self::Snapshot(s.to_string()));
        }
        if let Some(b) = branch {
            validate_ref_token("branch", b)?;
            return Ok(Self::Branch(b.to_string()));
        }
        if let Some(t) = tag {
            validate_ref_token("tag", t)?;
            return Ok(Self::Tag(t.to_string()));
        }
        Ok(Self::Default)
    }

    /// Whether this ref always resolves to the same snapshot (only explicit snapshot ids do;
    /// branches and tags can move).
    pub fn is_immutable(&self) -> bool {
        matches!(self, Self::Snapshot(_))
    }

    /// Stable string identifying this ref (e.g. `branch:main`, `snapshot:<id>`) for use in
    /// external cache keys.
    pub fn cache_key_suffix(&self) -> String {
        match self {
            Self::Default => "branch:main".to_string(),
            Self::Branch(b) => format!("branch:{b}"),
            Self::Tag(t) => format!("tag:{t}"),
            Self::Snapshot(s) => format!("snapshot:{s}"),
        }
    }
}

/// Validate a ref or snapshot identifier against path traversal, percent escapes, and control bytes.
pub fn validate_ref_token(kind: &str, token: &str) -> Result<(), VirtualStoreError> {
    if token.is_empty() || token.len() > 256 {
        return Err(VirtualStoreError::InvalidRef {
            detail: format!("invalid Icechunk {kind} {token:?}: expected 1..=256 characters"),
        });
    }
    if token.contains("..")
        || token.chars().any(|c| {
            c.is_control() || c.is_whitespace() || matches!(c, '/' | '\\' | '%' | '?' | '#' | '\0')
        })
    {
        return Err(VirtualStoreError::InvalidRef {
            detail: format!("invalid Icechunk {kind} {token:?}: contains disallowed characters"),
        });
    }
    Ok(())
}

/// Encode raw bytes (`[u8; 8]` / `[u8; 12]`) using unpadded uppercase Crockford Base32, matching
/// `icechunk-format` (`base32::Alphabet::Crockford`).
pub fn encode_crockford(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity((bytes.len() * 8).div_ceil(5));
    let mut bit_buf: u32 = 0;
    let mut bits = 0u8;
    for &b in bytes {
        bit_buf = (bit_buf << 8) | u32::from(b);
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            let idx = ((bit_buf >> bits) & 0x1F) as usize;
            out.push(CROCKFORD[idx] as char);
        }
    }
    if bits > 0 {
        let idx = ((bit_buf << (5 - bits)) & 0x1F) as usize;
        out.push(CROCKFORD[idx] as char);
    }
    out
}

/// Minimum zstd window limit, so small caps still accept frames from streaming encoders.
const MIN_ZSTD_WINDOW_ALLOWANCE: u64 = 8 * 1024 * 1024;

/// Decompress a Zstd frame, failing once the output would exceed `cap` bytes.
fn zstd_decompress_capped(payload: &[u8], cap: usize) -> Result<Vec<u8>, VirtualStoreError> {
    let decode_err = |detail: String| VirtualStoreError::Decompress {
        what: "icechunk metadata (zstd)",
        detail,
    };
    // The decoder buffers a whole window (plus blocks) internally before yielding bytes, so the
    // window limit, not just the `Read` cap below, bounds its allocation. Frames that declare a
    // window beyond the cap (floored at a small allowance for streaming encoders) are refused.
    let window = u64::try_from(cap).unwrap_or(u64::MAX).clamp(
        MIN_ZSTD_WINDOW_ALLOWANCE,
        ruzstd::decoding::DEFAULT_MAX_WINDOW_SIZE,
    );
    let mut decoder = ruzstd::decoding::StreamingDecoder::new_with_max_window_size(payload, window)
        .map_err(|e| decode_err(e.to_string()))?;
    let mut out = Vec::new();
    decoder
        .by_ref()
        .take(u64::try_from(cap).unwrap_or(u64::MAX).saturating_add(1))
        .read_to_end(&mut out)
        .map_err(|e| decode_err(e.to_string()))?;
    if out.len() > cap {
        return Err(VirtualStoreError::CapExceeded {
            kind: "icechunk_manifest_bytes",
            computed: out.len(),
            cap,
        });
    }
    Ok(out)
}

/// Upper bound on the raw (on-disk) size of an Icechunk metadata object whose decoded payload is
/// capped at `max_decoded`: header plus payload plus worst-case Zstd framing overhead.
/// Overflow-safe for any `max_decoded`, including `usize::MAX`.
pub fn max_raw_object_bytes(max_decoded: usize) -> usize {
    max_decoded
        .saturating_add(max_decoded / 128)
        .saturating_add(HEADER_LEN + 1024)
}

/// Unwrap the 39-byte Icechunk binary file header and decompress Zstd payloads if configured.
///
/// `max_bytes` caps the decompressed payload size. Returns `(spec_version, payload)`.
pub fn unwrap_icechunk_file(
    raw: &[u8],
    expected_file_type: u8,
    max_bytes: usize,
) -> Result<(u8, Vec<u8>), VirtualStoreError> {
    if raw.len() < HEADER_LEN || !raw.starts_with(ICECHUNK_MAGIC) {
        return Err(VirtualStoreError::BadField {
            field: "icechunk.header",
            detail: "missing or invalid ICECHUNK binary file header".into(),
        });
    }
    let spec_version = raw[ICECHUNK_MAGIC.len() + IMPL_NAME_LEN];
    if spec_version != 1 && spec_version != 2 {
        return Err(VirtualStoreError::UnsupportedVersion(u64::from(
            spec_version,
        )));
    }
    let file_type = raw[ICECHUNK_MAGIC.len() + IMPL_NAME_LEN + 1];
    if file_type != expected_file_type {
        return Err(VirtualStoreError::BadField {
            field: "icechunk.file_type",
            detail: format!("expected Icechunk file type {expected_file_type}, got {file_type}"),
        });
    }
    let comp = raw[ICECHUNK_MAGIC.len() + IMPL_NAME_LEN + 2];
    let payload = &raw[HEADER_LEN..];
    let decoded = match comp {
        COMP_NONE => {
            if payload.len() > max_bytes {
                return Err(VirtualStoreError::CapExceeded {
                    kind: "icechunk_manifest_bytes",
                    computed: payload.len(),
                    cap: max_bytes,
                });
            }
            payload.to_vec()
        }
        COMP_ZSTD => zstd_decompress_capped(payload, max_bytes)?,
        other => {
            return Err(VirtualStoreError::Unsupported {
                feature: "icechunk compression",
                detail: format!("compression id {other} (supported: none, zstd)"),
            });
        }
    };
    Ok((spec_version, decoded))
}

// ============================================================================
// Minimal, safe, zero-unsafe FlatBuffers reader for Icechunk tables
// ============================================================================

fn fb_err(detail: impl Into<String>) -> VirtualStoreError {
    VirtualStoreError::BadField {
        field: "icechunk.flatbuffer",
        detail: detail.into(),
    }
}

impl From<FbError> for VirtualStoreError {
    fn from(err: FbError) -> Self {
        fb_err(err.into_detail())
    }
}

// ============================================================================
// Decoded Snapshot / Manifest / Repo structures
// ============================================================================

#[derive(Debug, Clone)]
struct ManifestRefEntry {
    manifest_id: String,
    extents: Vec<(u32, u32)>, // half-open [from, to) per dimension
}

impl ManifestRefEntry {
    fn contains(&self, coords: &[u32]) -> bool {
        if self.extents.is_empty() {
            return true;
        }
        if self.extents.len() != coords.len() {
            return false;
        }
        self.extents
            .iter()
            .zip(coords.iter())
            .all(|(&(from, to), &c)| c >= from && c < to)
    }
}

#[derive(Debug, Clone)]
enum DecodedChunkRef {
    Inline(Vec<u8>),
    Native {
        chunk_id: String,
        offset: u64,
        length: u64,
    },
    Virtual {
        location: String,
        offset: u64,
        length: u64,
    },
}

#[derive(Debug, Clone)]
struct ParsedSnapshot {
    snapshot_id: String,
    nodes: BTreeMap<String, ZarrNode>,
    array_docs: IcechunkMap<String, Value>,
    array_node_ids: IcechunkMap<String, [u8; 8]>,
    array_manifests: IcechunkMap<String, Vec<ManifestRefEntry>>,
}

type NodeChunkMap = IcechunkMap<[u8; 8], IcechunkMap<Vec<u32>, DecodedChunkRef>>;

fn normalize_icechunk_node_path(raw: &str) -> String {
    raw.trim_matches('/').to_string()
}

fn synthesize_array_meta(
    user_data: &[u8],
    shape: &[u64],
    chunk_counts: &[u32],
    dim_names: Option<Vec<String>>,
) -> Result<(ArrayMeta, Value), VirtualStoreError> {
    let mut val: Value = if user_data.is_empty() {
        serde_json::json!({})
    } else {
        serde_json::from_slice(user_data)?
    };
    let obj = val.as_object_mut().ok_or(VirtualStoreError::BadField {
        field: "node.user_data",
        detail: "Icechunk array user_data must be a JSON object".into(),
    })?;
    if obj.get("zarr_format").and_then(Value::as_u64).is_none() {
        obj.insert("zarr_format".into(), serde_json::json!(3));
    }
    obj.insert("node_type".into(), serde_json::json!("array"));
    if !obj.contains_key("shape") && !shape.is_empty() {
        obj.insert("shape".into(), serde_json::json!(shape));
    }
    if !obj.contains_key("chunk_grid") && !shape.is_empty() && shape.len() == chunk_counts.len() {
        let cshape: Vec<u64> = shape
            .iter()
            .zip(chunk_counts.iter())
            .map(|(&s, &nc)| {
                if nc == 0 {
                    s.max(1)
                } else {
                    s.div_ceil(u64::from(nc)).max(1)
                }
            })
            .collect();
        obj.insert(
            "chunk_grid".into(),
            serde_json::json!({
                "name": "regular",
                "configuration": { "chunk_shape": cshape }
            }),
        );
    }
    if !obj.contains_key("dimension_names")
        && let Some(names) = dim_names
    {
        obj.insert("dimension_names".into(), serde_json::json!(names));
    }
    let meta = ArrayMeta::from_v3_value(&val)?;
    Ok((meta, val))
}

fn parse_group_meta(user_data: &[u8]) -> Result<GroupMeta, VirtualStoreError> {
    if user_data.is_empty() {
        return Ok(GroupMeta::default());
    }
    let val: Value = serde_json::from_slice(user_data)?;
    let attrs = if let Some(a) = val.get("attributes").and_then(Value::as_object) {
        a.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
    } else if let Some(obj) = val.as_object() {
        let mut m = BTreeMap::new();
        for (k, v) in obj {
            if !matches!(
                k.as_str(),
                "zarr_format" | "node_type" | "consolidated_metadata"
            ) {
                m.insert(k.clone(), v.clone());
            }
        }
        m
    } else {
        BTreeMap::new()
    };
    Ok(GroupMeta { attributes: attrs })
}

fn parse_snapshot_bytes(raw: &[u8], max_bytes: usize) -> Result<ParsedSnapshot, VirtualStoreError> {
    let (_, decoded) = unwrap_icechunk_file(raw, FILE_TYPE_SNAPSHOT, max_bytes)?;
    let root = FbTable::root(&decoded)?;
    let id_bytes = root
        .get_bytes_inline::<12>(0)?
        .ok_or_else(|| fb_err("Snapshot missing id"))?;
    let snapshot_id = encode_crockford(&id_bytes);

    let mut nodes = BTreeMap::new();
    let mut array_docs = IcechunkMap::default();
    let mut array_node_ids = IcechunkMap::default();
    let mut array_manifests = IcechunkMap::default();

    for node_tab in root.get_table_vec(2)? {
        let node_id = node_tab
            .get_bytes_inline::<8>(0)?
            .ok_or_else(|| fb_err("NodeSnapshot missing id"))?;
        let raw_path = node_tab
            .get_str(1)?
            .ok_or_else(|| fb_err("NodeSnapshot missing path"))?;
        let path = normalize_icechunk_node_path(raw_path);
        if nodes.contains_key(&path) {
            return Err(fb_err(format!("duplicate node path {path:?} in snapshot")));
        }
        let user_data = node_tab.get_bytes_vec(2)?.unwrap_or(&[]);
        let node_data_type = node_tab.get_u8(3, 0)?;

        match node_data_type {
            1 => {
                // NodeData::Array
                let arr_tab = node_tab
                    .get_table(4)?
                    .ok_or_else(|| fb_err("Array node missing node_data"))?;
                let mut shape = Vec::new();
                let mut chunk_counts = Vec::new();
                let shape_v2 = arr_tab.get_table_vec(3)?;
                if !shape_v2.is_empty() {
                    for ds in shape_v2 {
                        shape.push(ds.get_u64(0, 0)?);
                        chunk_counts.push(ds.get_u32(1, 0)?);
                    }
                } else {
                    for s_bytes in arr_tab.get_struct_vec_slice(0, 16)? {
                        shape.push(read_u64_le(s_bytes, 0)?);
                        chunk_counts.push(read_u32_le(s_bytes, 8)?);
                    }
                }
                let dim_names_tabs = arr_tab.get_table_vec(1)?;
                let dim_names = if dim_names_tabs.is_empty() {
                    None
                } else {
                    let mut names = Vec::with_capacity(dim_names_tabs.len());
                    for dn in dim_names_tabs {
                        names.push(dn.get_str(0)?.unwrap_or("").to_string());
                    }
                    Some(names)
                };

                let mut mrefs = Vec::new();
                for mr in arr_tab.get_table_vec(2)? {
                    let mid_bytes = mr
                        .get_bytes_inline::<12>(0)?
                        .ok_or_else(|| fb_err("ManifestRef missing object_id"))?;
                    let manifest_id = encode_crockford(&mid_bytes);
                    let mut extents = Vec::new();
                    for ex_bytes in mr.get_struct_vec_slice(1, 8)? {
                        extents.push((read_u32_le(ex_bytes, 0)?, read_u32_le(ex_bytes, 4)?));
                    }
                    mrefs.push(ManifestRefEntry {
                        manifest_id,
                        extents,
                    });
                }

                let (meta, doc) =
                    synthesize_array_meta(user_data, &shape, &chunk_counts, dim_names)?;
                nodes.insert(path.clone(), ZarrNode::Array(meta));
                array_docs.insert(path.clone(), doc);
                array_node_ids.insert(path.clone(), node_id);
                array_manifests.insert(path, mrefs);
            }
            2 => {
                // NodeData::Group
                let gmeta = parse_group_meta(user_data)?;
                nodes.insert(path, ZarrNode::Group(gmeta));
            }
            other => {
                return Err(fb_err(format!("unexpected NodeData discriminant {other}")));
            }
        }
    }

    Ok(ParsedSnapshot {
        snapshot_id,
        nodes,
        array_docs,
        array_node_ids,
        array_manifests,
    })
}

fn parse_manifest_bytes(raw: &[u8], max_bytes: usize) -> Result<NodeChunkMap, VirtualStoreError> {
    let (_, decoded) = unwrap_icechunk_file(raw, FILE_TYPE_MANIFEST, max_bytes)?;
    let root = FbTable::root(&decoded)?;
    let mut out: NodeChunkMap = IcechunkMap::default();

    for arr_tab in root.get_table_vec(1)? {
        let node_id = arr_tab
            .get_bytes_inline::<8>(0)?
            .ok_or_else(|| fb_err("ArrayManifest missing node_id"))?;
        let mut chunks = IcechunkMap::default();
        for cref in arr_tab.get_table_vec(1)? {
            let coords = cref.get_u32_vec(0)?;
            let payload = if let Some(inline) = cref.get_bytes_vec(1)? {
                DecodedChunkRef::Inline(inline.to_vec())
            } else if let Some(cid) = cref.get_bytes_inline::<12>(4)? {
                DecodedChunkRef::Native {
                    chunk_id: encode_crockford(&cid),
                    offset: cref.get_u64(2, 0)?,
                    length: cref.get_u64(3, 0)?,
                }
            } else if let Some(loc) = cref.get_str(5)? {
                DecodedChunkRef::Virtual {
                    location: loc.to_string(),
                    offset: cref.get_u64(2, 0)?,
                    length: cref.get_u64(3, 0)?,
                }
            } else if cref.get_bytes_vec(8)?.is_some() {
                return Err(VirtualStoreError::Unsupported {
                    feature: "icechunk compressed location dictionary",
                    detail: format!(
                        "chunk {coords:?} (supported: plain location strings, native chunk refs, inline chunks)"
                    ),
                });
            } else {
                continue;
            };
            chunks.insert(coords, payload);
        }
        out.insert(node_id, chunks);
    }
    Ok(out)
}

fn parse_repo_info_ref(
    raw: &[u8],
    ref_spec: &IcechunkRef,
    max_bytes: usize,
) -> Result<Option<String>, VirtualStoreError> {
    let (_, decoded) = unwrap_icechunk_file(raw, FILE_TYPE_REPO, max_bytes)?;
    let root = FbTable::root(&decoded)?;
    let snap_tabs = root.get_table_vec(4)?;
    let lookup = |vec_slot: usize, name: &str| -> Result<Option<String>, VirtualStoreError> {
        for r in root.get_table_vec(vec_slot)? {
            if r.get_str(0)? == Some(name) {
                let idx = r.get_u32(1, u32::MAX)? as usize;
                let Some(s) = snap_tabs.get(idx) else {
                    return Err(fb_err("Repo Ref snapshot_index out of bounds"));
                };
                if let Some(id_bytes) = s.get_bytes_inline::<12>(0)? {
                    return Ok(Some(encode_crockford(&id_bytes)));
                }
            }
        }
        Ok(None)
    };
    match ref_spec {
        IcechunkRef::Default => lookup(2, "main"),
        IcechunkRef::Branch(name) => lookup(2, name),
        IcechunkRef::Tag(name) => lookup(1, name),
        IcechunkRef::Snapshot(s) => Ok(Some(s.clone())),
    }
}

fn parse_ref_json_snapshot(bytes: &[u8], key: &str) -> Result<String, VirtualStoreError> {
    let val: Value = serde_json::from_slice(bytes)?;
    let snap = val
        .get("snapshot")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| VirtualStoreError::BadField {
            field: "snapshot",
            detail: format!("Icechunk ref object {key:?} missing 'snapshot' string"),
        })?;
    validate_ref_token("snapshot", snap)?;
    Ok(snap.to_string())
}

/// Virtual-chunk-container policy declared by a repository's `config.yaml`.
///
/// `Unconfigured` (no `config.yaml`, or no `virtual_chunk_containers` key) leaves virtual targets
/// to the endpoint policy alone. `Restricted` is an explicit allowlist: an empty list (`[]` / `{}`
/// or a block without any `url_prefix`) denies every virtual target.
#[derive(Clone, Debug, PartialEq, Eq)]
enum VccPolicy {
    Unconfigured,
    Restricted(Vec<String>),
}

impl VccPolicy {
    fn prefixes(&self) -> &[String] {
        match self {
            Self::Unconfigured => &[],
            Self::Restricted(p) => p,
        }
    }

    fn check(&self, uri: &str) -> Result<(), VirtualStoreError> {
        match self {
            Self::Restricted(p) if !is_allowed_by_prefixes(p, uri) => {
                Err(VirtualStoreError::Forbidden(uri.to_string()))
            }
            _ => Ok(()),
        }
    }
}

/// Extract `url_prefix` strings from `config.yaml` under `virtual_chunk_containers`.
fn parse_vcc_policy_from_config_yaml(text: &str) -> VccPolicy {
    let mut out = Vec::new();
    let mut declared = false;
    let mut in_vcc = false;
    let mut vcc_indent = 0usize;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        if let Some(rest) = trimmed.strip_prefix("virtual_chunk_containers:") {
            declared = true;
            if rest.trim() == "[]" || rest.trim() == "{}" {
                in_vcc = false;
            } else {
                in_vcc = true;
                vcc_indent = indent;
            }
            continue;
        }
        if in_vcc {
            if indent <= vcc_indent && !trimmed.starts_with('-') {
                in_vcc = false;
                continue;
            }
            let after_dash = trimmed.trim_start_matches('-').trim_start();
            if let Some(val) = after_dash
                .strip_prefix("url_prefix:")
                .or_else(|| after_dash.strip_prefix("prefix:"))
            {
                let cleaned = val
                    .trim()
                    .trim_matches(|c| c == '"' || c == '\'')
                    .to_string();
                if !cleaned.is_empty() {
                    out.push(cleaned);
                }
            }
        }
    }
    if declared {
        VccPolicy::Restricted(out)
    } else {
        VccPolicy::Unconfigured
    }
}

/// Cap on a `refs/**/ref.json` object (a tiny JSON document naming one snapshot id).
const MAX_REF_JSON_BYTES: usize = 64 * 1024;
/// Cap on a repository `config.yaml`.
const MAX_CONFIG_YAML_BYTES: usize = 4 * 1024 * 1024;

/// Existence probe that never buffers more than `cap` bytes (via [`ZarrStore::get_bounded`]).
/// An object over the cap still exists; any other error counts as absent.
async fn object_exists_bounded(store: &dyn ZarrStore, key: &str, cap: usize) -> bool {
    match store.get_bounded(key, cap).await {
        Ok(found) => found.is_some(),
        Err(VirtualStoreError::CapExceeded { .. }) => true,
        Err(_) => false,
    }
}

/// Probe whether `store` looks like an Icechunk repository (used to distinguish plain Zarr stores
/// cleanly with zero false positives).
pub async fn looks_like_icechunk(store: &dyn ZarrStore, explicit_ref: &IcechunkRef) -> bool {
    if *explicit_ref != IcechunkRef::Default {
        return true;
    }
    let repo_cap = max_raw_object_bytes(VirtualStoreConfig::default().max_manifest_bytes);
    if object_exists_bounded(store, "refs/branch.main/ref.json", MAX_REF_JSON_BYTES).await
        || object_exists_bounded(store, "repo", repo_cap).await
        || object_exists_bounded(store, "config.yaml", MAX_CONFIG_YAML_BYTES).await
    {
        return true;
    }
    matches!(
        store.list_prefix_objects("refs/branch.main/", 4).await,
        Ok(Some(list)) if !list.is_empty()
    )
}

/// Resolve an [`IcechunkRef`] to a concrete `snapshot_id` (`refs/`, `list_prefix_objects`, or
/// v2 `repo`) using [`VirtualStoreConfig::default`].
pub async fn resolve_snapshot_id(
    store: &dyn ZarrStore,
    ref_spec: &IcechunkRef,
) -> Result<String, VirtualStoreError> {
    resolve_snapshot_id_with_config(store, ref_spec, &VirtualStoreConfig::default()).await
}

/// Like [`resolve_snapshot_id`] but honoring `config.max_manifest_bytes` for the v2 `repo` file.
pub async fn resolve_snapshot_id_with_config(
    store: &dyn ZarrStore,
    ref_spec: &IcechunkRef,
    config: &VirtualStoreConfig,
) -> Result<String, VirtualStoreError> {
    // `IcechunkRef` variants are public, so re-validate here rather than trusting `from_parts`.
    match ref_spec {
        IcechunkRef::Default => {}
        IcechunkRef::Branch(b) => validate_ref_token("branch", b)?,
        IcechunkRef::Tag(t) => validate_ref_token("tag", t)?,
        IcechunkRef::Snapshot(s) => validate_ref_token("snapshot", s)?,
    }
    let max_bytes = config.max_manifest_bytes;
    let raw_cap = max_raw_object_bytes(max_bytes);
    match ref_spec {
        IcechunkRef::Snapshot(s) => Ok(s.clone()),
        IcechunkRef::Tag(name) => {
            if store
                .get_bounded(
                    &format!("refs/tag.{name}/ref.json.deleted"),
                    MAX_REF_JSON_BYTES,
                )
                .await?
                .is_some()
            {
                return Err(VirtualStoreError::NotFound {
                    key: format!("refs/tag.{name}"),
                });
            }
            let key = format!("refs/tag.{name}/ref.json");
            if let Some(bytes) = store.get_bounded(&key, MAX_REF_JSON_BYTES).await? {
                return parse_ref_json_snapshot(&bytes, &key);
            }
            if let Some(repo_raw) = store.get_bounded("repo", raw_cap).await?
                && let Some(snap) = parse_repo_info_ref(&repo_raw, ref_spec, max_bytes)?
            {
                return Ok(snap);
            }
            Err(VirtualStoreError::NotFound { key })
        }
        IcechunkRef::Branch(_) | IcechunkRef::Default => {
            let branch = match ref_spec {
                IcechunkRef::Branch(b) => b.as_str(),
                _ => "main",
            };
            let ref_json_key = format!("refs/branch.{branch}/ref.json");
            if let Some(bytes) = store.get_bounded(&ref_json_key, MAX_REF_JSON_BYTES).await? {
                return parse_ref_json_snapshot(&bytes, &ref_json_key);
            }
            let prefix = format!("refs/branch.{branch}/");
            let mut repo_checked = false;
            match store.list_prefix_objects(&prefix, 64).await {
                Ok(Some(mut keys)) => {
                    keys.sort();
                    if let Some(first_json) = keys
                        .into_iter()
                        .find(|k| k.ends_with(".json") && !k.ends_with(".deleted"))
                    {
                        let full_key = format!("{prefix}{first_json}");
                        let Some(bytes) = store.get_bounded(&full_key, MAX_REF_JSON_BYTES).await?
                        else {
                            return Err(VirtualStoreError::NotFound { key: full_key });
                        };
                        return parse_ref_json_snapshot(&bytes, &full_key);
                    }
                }
                Ok(None) | Err(VirtualStoreError::UnsupportedOperation { .. }) => {
                    repo_checked = true;
                    if let Some(repo_raw) = store.get_bounded("repo", raw_cap).await?
                        && let Some(snap) = parse_repo_info_ref(&repo_raw, ref_spec, max_bytes)?
                    {
                        return Ok(snap);
                    }
                    if matches!(ref_spec, IcechunkRef::Branch(_)) {
                        return Err(VirtualStoreError::UnsupportedOperation {
                            detail: format!(
                                "cannot list Icechunk branch '{branch}' over plain HTTP(S) without prefix listing or v2 repo index; specify an explicit snapshot or tag, or use s3:// / gs:// / az://"
                            ),
                        });
                    }
                }
                Err(e) => return Err(e),
            }
            if !repo_checked
                && let Some(repo_raw) = store.get_bounded("repo", raw_cap).await?
                && let Some(snap) = parse_repo_info_ref(&repo_raw, ref_spec, max_bytes)?
            {
                return Ok(snap);
            }
            Err(VirtualStoreError::NotFound {
                key: format!("refs/branch.{branch}"),
            })
        }
    }
}

/// Bounded FIFO map keyed by manifest id.
#[derive(Debug)]
struct BoundedFifoCache<V> {
    map: HashMap<String, V>,
    order: VecDeque<String>,
    cap: usize,
}

impl<V> BoundedFifoCache<V> {
    fn new(cap: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            cap: cap.max(1),
        }
    }

    fn get(&self, key: &str) -> Option<&V> {
        self.map.get(key)
    }

    fn insert_if_absent(&mut self, key: String, value: V) {
        if self.map.contains_key(&key) {
            return;
        }
        while self.map.len() >= self.cap
            && let Some(oldest) = self.order.pop_front()
        {
            self.map.remove(&oldest);
        }
        self.order.push_back(key.clone());
        self.map.insert(key, value);
    }
}

/// FNV-1a 64-bit hash, used to fingerprint `config.yaml` bytes.
fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |state, &b| {
        (state ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// [`ZarrStore`] + [`VirtualChunkResolver`] backed by a pinned snapshot of an Icechunk repo.
///
/// Reading `"<array>/zarr.json"` returns the array's Zarr v3 metadata; reading
/// `"<array>/c/<i>/<j>/…"` resolves the chunk through the snapshot's manifests (inline bytes,
/// native `chunks/<id>` slices, or external virtual chunks).
pub struct IcechunkStore {
    backing: Arc<dyn ZarrStore>,
    snapshot: ParsedSnapshot,
    hierarchy: Arc<ZarrHierarchy>,
    vcc_policy: VccPolicy,
    config_fingerprint: String,
    config: VirtualStoreConfig,
    manifests: Mutex<BoundedFifoCache<Arc<NodeChunkMap>>>,
}

impl std::fmt::Debug for IcechunkStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IcechunkStore")
            .field("snapshot_id", &self.snapshot.snapshot_id)
            .field("vcc_policy", &self.vcc_policy)
            .field("config_fingerprint", &self.config_fingerprint)
            .finish_non_exhaustive()
    }
}

impl IcechunkStore {
    /// Compute a deterministic fingerprint for raw `config.yaml` bytes (or `None` when absent).
    pub fn config_yaml_fingerprint(config_yaml: Option<&[u8]>) -> String {
        match config_yaml {
            Some(bytes) => format!("cfg:{}:{:016x}", bytes.len(), fnv1a64(bytes)),
            None => "cfg:none".to_string(),
        }
    }

    /// Open a resolved `snapshot_id` (fetching `snapshots/<snapshot_id>` and optional
    /// `config.yaml`) with [`VirtualStoreConfig::default`].
    pub async fn open_snapshot(
        backing: Arc<dyn ZarrStore>,
        snapshot_id: &str,
    ) -> Result<Arc<Self>, VirtualStoreError> {
        Self::open_snapshot_with_config(backing, snapshot_id, VirtualStoreConfig::default()).await
    }

    /// Like [`Self::open_snapshot`] with explicit policy configuration.
    pub async fn open_snapshot_with_config(
        backing: Arc<dyn ZarrStore>,
        snapshot_id: &str,
        config: VirtualStoreConfig,
    ) -> Result<Arc<Self>, VirtualStoreError> {
        let cfg_bytes = backing
            .get_bounded("config.yaml", MAX_CONFIG_YAML_BYTES)
            .await?;
        Self::open_snapshot_with_config_yaml(backing, snapshot_id, cfg_bytes.as_deref(), config)
            .await
    }

    /// Open a resolved `snapshot_id` using caller-fetched `config.yaml` bytes, so the config
    /// fingerprint and the parsed virtual-chunk-container policy derive from the exact same bytes.
    pub async fn open_snapshot_with_config_yaml(
        backing: Arc<dyn ZarrStore>,
        snapshot_id: &str,
        config_yaml: Option<&[u8]>,
        config: VirtualStoreConfig,
    ) -> Result<Arc<Self>, VirtualStoreError> {
        validate_ref_token("snapshot", snapshot_id)?;
        let snap_key = format!("snapshots/{snapshot_id}");
        let snap_raw = backing
            .get_bounded(&snap_key, max_raw_object_bytes(config.max_manifest_bytes))
            .await?
            .ok_or(VirtualStoreError::NotFound { key: snap_key })?;
        let snapshot = parse_snapshot_bytes(&snap_raw, config.max_manifest_bytes)?;
        if snapshot.snapshot_id != snapshot_id {
            return Err(fb_err(format!(
                "expected snapshot {snapshot_id}, found {}",
                snapshot.snapshot_id
            )));
        }
        let hierarchy = Arc::new(ZarrHierarchy::from_v3_nodes(snapshot.nodes.clone()));
        let config_fingerprint = Self::config_yaml_fingerprint(config_yaml);
        let vcc_policy = match config_yaml {
            Some(cfg_bytes) => {
                parse_vcc_policy_from_config_yaml(&String::from_utf8_lossy(cfg_bytes))
            }
            None => VccPolicy::Unconfigured,
        };
        let manifests = Mutex::new(BoundedFifoCache::new(config.max_cached_manifests));
        #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
        let store = Arc::new(Self {
            backing,
            snapshot,
            hierarchy,
            vcc_policy,
            config_fingerprint,
            config,
            manifests,
        });
        Ok(store)
    }

    /// Resolve `ref_spec` and open the resulting snapshot in one call with
    /// [`VirtualStoreConfig::default`].
    pub async fn open(
        backing: Arc<dyn ZarrStore>,
        ref_spec: &IcechunkRef,
    ) -> Result<Arc<Self>, VirtualStoreError> {
        Self::open_with_config(backing, ref_spec, VirtualStoreConfig::default()).await
    }

    /// Like [`Self::open`] with explicit policy configuration.
    pub async fn open_with_config(
        backing: Arc<dyn ZarrStore>,
        ref_spec: &IcechunkRef,
        config: VirtualStoreConfig,
    ) -> Result<Arc<Self>, VirtualStoreError> {
        let snapshot_id = resolve_snapshot_id_with_config(&*backing, ref_spec, &config).await?;
        Self::open_snapshot_with_config(backing, &snapshot_id, config).await
    }

    /// Fingerprint of the `config.yaml` this store was opened with (see
    /// [`Self::config_yaml_fingerprint`]); useful as part of external cache keys.
    pub fn config_fingerprint(&self) -> &str {
        &self.config_fingerprint
    }

    /// Policy configuration this store was opened with.
    pub fn config(&self) -> &VirtualStoreConfig {
        &self.config
    }

    /// Virtual chunk container URL prefixes declared by the repository's `config.yaml`.
    pub fn virtual_chunk_container_prefixes(&self) -> &[String] {
        self.vcc_policy.prefixes()
    }

    /// Crockford-Base32 id of the pinned snapshot.
    pub fn snapshot_id(&self) -> &str {
        &self.snapshot.snapshot_id
    }

    /// Zarr hierarchy (groups and arrays) of the pinned snapshot.
    pub fn hierarchy(&self) -> Arc<ZarrHierarchy> {
        Arc::clone(&self.hierarchy)
    }

    fn parse_chunk_key(&self, key: &str) -> Option<(String, Vec<u32>)> {
        let norm = key.trim_matches('/');
        if norm == "c" {
            return self
                .snapshot
                .array_node_ids
                .contains_key("")
                .then(|| (String::new(), Vec::new()));
        }
        if let Some(rest) = norm.strip_prefix("c/") {
            let coords = parse_u32_coords(rest)?;
            return self
                .snapshot
                .array_node_ids
                .contains_key("")
                .then_some((String::new(), coords));
        }
        if let Some(array_path) = norm.strip_suffix("/c") {
            return self
                .snapshot
                .array_node_ids
                .contains_key(array_path)
                .then(|| (array_path.to_string(), Vec::new()));
        }
        if let Some((array_path, tail)) = norm.rsplit_once("/c/") {
            let coords = parse_u32_coords(tail)?;
            return self
                .snapshot
                .array_node_ids
                .contains_key(array_path)
                .then(|| (array_path.to_string(), coords));
        }
        None
    }

    async fn load_manifest(
        &self,
        manifest_id: &str,
    ) -> Result<Arc<NodeChunkMap>, VirtualStoreError> {
        if let Some(hit) = self
            .manifests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(manifest_id)
            .cloned()
        {
            return Ok(hit);
        }
        let mkey = format!("manifests/{manifest_id}");
        let raw = self
            .backing
            .get_bounded(&mkey, max_raw_object_bytes(self.config.max_manifest_bytes))
            .await?
            .ok_or(VirtualStoreError::NotFound { key: mkey })?;
        let parsed = Arc::new(parse_manifest_bytes(&raw, self.config.max_manifest_bytes)?);
        self.manifests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert_if_absent(manifest_id.to_string(), Arc::clone(&parsed));
        Ok(parsed)
    }

    fn authorize_external_uri(&self, uri: &str) -> Result<(), VirtualStoreError> {
        self.vcc_policy.check(uri)?;
        authorize_endpoint(&self.config, self.backing.is_remote_store(), uri)?;
        self.backing.check_external_uri(uri)
    }

    async fn lookup_chunk_ref(
        &self,
        key: &str,
    ) -> Result<Option<DecodedChunkRef>, VirtualStoreError> {
        let Some((array_path, coords)) = self.parse_chunk_key(key) else {
            return Ok(None);
        };
        let Some(&node_id) = self.snapshot.array_node_ids.get(&array_path) else {
            return Ok(None);
        };
        let Some(mrefs) = self.snapshot.array_manifests.get(&array_path) else {
            return Ok(None);
        };
        for mref in mrefs {
            if !mref.contains(&coords) {
                continue;
            }
            let manifest = self.load_manifest(&mref.manifest_id).await?;
            if let Some(cref) = manifest.get(&node_id).and_then(|m| m.get(&coords)) {
                return Ok(Some(cref.clone()));
            }
        }
        Ok(None)
    }
}

fn parse_u32_coords(tail: &str) -> Option<Vec<u32>> {
    tail.split('/')
        .map(|s| s.parse::<u32>().ok())
        .collect::<Option<Vec<u32>>>()
}

/// Prefix of the [`ChunkLocation::StoreKey`] values [`IcechunkStore::resolve_chunk`] returns for
/// native chunks. The remainder is the *logical* chunk key, never a raw `chunks/<id>` address, so
/// the key can only be redeemed by re-resolving through the snapshot and its manifests.
const NATIVE_KEY_PREFIX: &str = "__icechunk_native__/";

impl IcechunkStore {
    fn prepare_read<'a>(
        &'a self,
        key: &'a str,
    ) -> (
        &'a dyn ZarrStore,
        &'a str,
        impl std::future::Future<Output = Result<Option<ChunkTarget>, VirtualStoreError>> + 'a,
    ) {
        (self.backing.as_ref(), key, self.resolve_target(key))
    }

    async fn resolve_target(&self, key: &str) -> Result<Option<ChunkTarget>, VirtualStoreError> {
        let norm = key.trim_matches('/');
        if norm.ends_with("/zarr.json") || norm == "zarr.json" {
            let node_path = norm.strip_suffix("/zarr.json").unwrap_or("");
            if let Some(ZarrNode::Group(group)) = self.snapshot.nodes.get(node_path) {
                let json = node_to_v3_json(group);
                return Ok(Some(ChunkTarget::Inline(serde_json::to_vec(&json)?)));
            }
            let json = self.snapshot.array_docs.get(node_path);
            return Ok(json
                .map(serde_json::to_vec)
                .transpose()?
                .map(ChunkTarget::Inline));
        }
        let Some(cref) = self.lookup_chunk_ref(key).await? else {
            return Ok(None);
        };
        let target = match cref {
            DecodedChunkRef::Inline(b) => ChunkTarget::Inline(b),
            DecodedChunkRef::Native {
                chunk_id,
                offset,
                length,
            } => ChunkTarget::StoreByteRange {
                key: format!("chunks/{chunk_id}"),
                offset,
                length,
            },
            DecodedChunkRef::Virtual {
                location,
                offset,
                length,
            } => ChunkTarget::ExternalByteRange {
                uri: location.into(),
                offset,
                length,
            },
        };
        Ok(Some(target))
    }
}

impl VirtualChunkResolver for IcechunkStore {
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<ChunkLocation>, VirtualStoreError>> {
        Box::pin(async move {
            let Some(cref) = self.lookup_chunk_ref(key).await? else {
                return Ok(None);
            };
            let loc = match cref {
                DecodedChunkRef::Inline(b) => ChunkLocation::Inline(b),
                DecodedChunkRef::Native { .. } => {
                    ChunkLocation::StoreKey(format!("{NATIVE_KEY_PREFIX}{key}"))
                }
                DecodedChunkRef::Virtual {
                    location,
                    offset,
                    length,
                } => {
                    self.authorize_external_uri(&location)?;
                    ChunkLocation::ByteRange {
                        uri: location.into(),
                        offset,
                        length,
                    }
                }
            };
            Ok(Some(loc))
        })
    }
}

impl ZarrStore for IcechunkStore {
    fn get_resolved_store_key<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
        Box::pin(async move {
            if let Some(logical) = key.strip_prefix(NATIVE_KEY_PREFIX) {
                // Only keys minted by `resolve_chunk` are honoured: re-resolve the logical key
                // through the snapshot instead of trusting caller-supplied chunk ids / offsets.
                return match self.lookup_chunk_ref(logical).await? {
                    Some(DecodedChunkRef::Native {
                        chunk_id,
                        offset,
                        length,
                    }) => {
                        let target = ChunkTarget::StoreByteRange {
                            key: format!("chunks/{chunk_id}"),
                            offset,
                            length,
                        };
                        fetch_target_get(self, self.backing.as_ref(), logical, target).await
                    }
                    _ => Ok(None),
                };
            }
            self.backing.get(key).await
        })
    }

    crate::impl_resolved_reads!();

    fn virtual_resolver(&self) -> Option<&dyn VirtualChunkResolver> {
        Some(self)
    }

    fn is_remote_store(&self) -> bool {
        self.backing.is_remote_store()
    }

    fn max_chunk_bytes(&self) -> usize {
        self.config.max_chunk_bytes
    }

    fn check_external_uri(&self, uri: &str) -> Result<(), VirtualStoreError> {
        self.authorize_external_uri(uri)
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, VirtualStoreError>> {
        Box::pin(async move {
            self.authorize_external_uri(uri)?;
            check_external_range_batch(self.config.max_chunk_bytes, uri, ranges)?;
            self.backing.get_external_ranges(uri, ranges).await
        })
    }

    fn get_external_object<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
        Box::pin(async move {
            self.authorize_external_uri(uri)?;
            self.backing.get_external_object(uri, max_bytes).await
        })
    }
}

fn node_to_v3_json(group: &GroupMeta) -> Value {
    let attrs: Map<String, Value> = group
        .attributes
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    serde_json::json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": attrs,
    })
}

#[cfg(test)]
mod tests;
