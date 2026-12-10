//! Pure-Rust Kerchunk v1 JSON reference store reader (`version: 1`).
//!
//! Reads Kerchunk / fsspec `ReferenceFileSystem` JSON manifests into [`KerchunkStore`], which
//! implements both [`VirtualChunkResolver`] and [`ZarrStore`] so virtual NetCDF-4 / HDF5 /
//! GeoTIFF-backed Zarr datasets can be read without `libhdf5` or any cloud SDK.
//!
//! Supported: inline strings, `base64:` payloads, `[uri]` whole-object and `[uri, offset, length]`
//! byte-range references, `templates` expansion (`{{name}}`), and relative target URIs resolved
//! against the manifest location.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use base64::Engine as _;
use serde_json::Value;
use std::collections::HashMap as KerchunkMap;

use crate::config::{DEFAULT_MAX_KERCHUNK_MANIFEST_BYTES, VirtualStoreConfig};
use crate::error::VirtualStoreError;
use crate::hierarchy::ZarrHierarchy;
use crate::meta::ZarrVersion;
use crate::policy::authorize_endpoint;
use crate::store::{BoxFuture, ChunkLocation, VirtualChunkResolver, ZarrStore};
use crate::text::normalize_path_segments as normalize_rel_segments;
use crate::uri::{classify_uri_base, is_remote_uri, resolve_against_base};
use crate::virtual_store::{ChunkTarget, check_external_range_batch};

/// Default upper bound (128 MiB) when loading a Kerchunk v1 JSON manifest.
pub const MAX_KERCHUNK_MANIFEST_BYTES: usize = DEFAULT_MAX_KERCHUNK_MANIFEST_BYTES;

/// A virtual Zarr store backed by a parsed Kerchunk v1 JSON reference manifest.
///
/// Inline metadata/chunk payloads stay resident as bytes, while external `[uri]` / `[uri, off, len]`
/// chunk references share interned [`Arc<str>`] target URIs and resolve lazily through the
/// [`VirtualChunkResolver`] seam into `inner`'s [`ZarrStore::get_external_ranges`] /
/// [`ZarrStore::get_external_object`].
pub struct KerchunkStore<S> {
    inner: S,
    refs: KerchunkMap<String, ChunkLocation>,
    dirs: KerchunkMap<String, Vec<String>>,
    v2_meta_inline: Vec<(String, Value)>,
    has_external_meta: bool,
    has_v3_root: bool,
    unique_external_uris: usize,
    manifest_remote: bool,
    config: VirtualStoreConfig,
}

impl<S> std::fmt::Debug for KerchunkStore<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KerchunkStore")
            .field("refs", &self.refs.len())
            .field("has_external_meta", &self.has_external_meta)
            .field("has_v3_root", &self.has_v3_root)
            .field("unique_external_uris", &self.unique_external_uris)
            .field("manifest_remote", &self.manifest_remote)
            .finish_non_exhaustive()
    }
}

impl<S: ZarrStore> KerchunkStore<S> {
    /// Parse a Kerchunk v1 JSON manifest (`bytes`) opened from `manifest_uri` wrapping `inner`,
    /// using [`VirtualStoreConfig::default`].
    pub fn from_json_bytes(
        inner: S,
        manifest_uri: &str,
        bytes: &[u8],
    ) -> Result<Self, VirtualStoreError> {
        Self::from_json_bytes_with_config(inner, manifest_uri, bytes, VirtualStoreConfig::default())
    }

    /// Like [`Self::from_json_bytes`] with explicit size caps and URL allowlist.
    pub fn from_json_bytes_with_config(
        inner: S,
        manifest_uri: &str,
        bytes: &[u8],
        config: VirtualStoreConfig,
    ) -> Result<Self, VirtualStoreError> {
        if bytes.len() > config.max_kerchunk_manifest_bytes {
            return Err(VirtualStoreError::CapExceeded {
                kind: "kerchunk_manifest_bytes",
                computed: bytes.len(),
                cap: config.max_kerchunk_manifest_bytes,
            });
        }
        let root: Value = serde_json::from_slice(bytes)?;
        let obj = root.as_object().ok_or(VirtualStoreError::BadField {
            field: "root",
            detail: "Kerchunk manifest must be a JSON object".into(),
        })?;

        match obj.get("version") {
            Some(Value::Number(n)) => match n.as_u64() {
                Some(1) => {}
                Some(other) => return Err(VirtualStoreError::UnsupportedVersion(other)),
                None => {
                    return Err(VirtualStoreError::BadField {
                        field: "version",
                        detail: format!("Kerchunk manifest version must be integer 1, got {n}"),
                    });
                }
            },
            Some(other) => {
                return Err(VirtualStoreError::BadField {
                    field: "version",
                    detail: format!("Kerchunk manifest version must be integer 1, got {other}"),
                });
            }
            None => return Err(VirtualStoreError::MissingField { field: "version" }),
        }

        let mut templates: KerchunkMap<String, String> = KerchunkMap::default();
        if let Some(tval) = obj.get("templates")
            && !tval.is_null()
        {
            let tobj = tval.as_object().ok_or(VirtualStoreError::BadField {
                field: "templates",
                detail: "Kerchunk templates must be a JSON object".into(),
            })?;
            for (k, v) in tobj {
                let Some(s) = v.as_str() else {
                    return Err(VirtualStoreError::BadField {
                        field: "templates",
                        detail: format!("template {k:?} value must be a JSON string"),
                    });
                };
                templates.insert(k.clone(), s.to_string());
            }
        }

        let refs_obj = obj
            .get("refs")
            .and_then(Value::as_object)
            .ok_or(VirtualStoreError::MissingField { field: "refs" })?;

        let mut uri_interner: KerchunkMap<String, Arc<str>> = KerchunkMap::default();
        let mut refs: KerchunkMap<String, ChunkLocation> =
            KerchunkMap::with_capacity_and_hasher(refs_obj.len(), Default::default());
        let mut dir_sets: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut v2_meta_inline: Vec<(String, Value)> = Vec::new();
        let mut has_external_meta = false;
        let mut has_v3_root = false;
        let mut budget = ExpansionBudget {
            per_target: config.max_kerchunk_target_uri_bytes,
            remaining: config.max_kerchunk_expanded_bytes,
            cap: config.max_kerchunk_expanded_bytes,
        };

        for (raw_key, raw_val) in refs_obj {
            let key = raw_key.trim_start_matches('/').to_string();
            if key.is_empty() {
                continue;
            }
            if key == "zarr.json" {
                has_v3_root = true;
            }

            let loc = parse_ref_entry(
                &key,
                raw_val,
                manifest_uri,
                &templates,
                &mut uri_interner,
                &mut budget,
            )?;

            if is_metadata_key(&key) {
                record_dir_ancestors(&key, &mut dir_sets);
                if key == ".zgroup"
                    || key == ".zarray"
                    || key == ".zattrs"
                    || key.ends_with("/.zgroup")
                    || key.ends_with("/.zarray")
                    || key.ends_with("/.zattrs")
                {
                    match &loc {
                        ChunkLocation::Inline(bytes) => {
                            let v: Value = serde_json::from_slice(bytes).map_err(|e| {
                                VirtualStoreError::BadField {
                                    field: "refs",
                                    detail: format!("invalid JSON metadata for {key:?}: {e}"),
                                }
                            })?;
                            v2_meta_inline.push((key.clone(), v));
                        }
                        _ => {
                            has_external_meta = true;
                        }
                    }
                } else if key == ".zmetadata" {
                    if !matches!(&loc, ChunkLocation::Inline(_)) {
                        has_external_meta = true;
                    }
                } else {
                    has_external_meta = true;
                }
            }

            refs.insert(key, loc);
        }

        let dirs: KerchunkMap<String, Vec<String>> = dir_sets
            .into_iter()
            .map(|(dir, set)| (dir, set.into_iter().collect()))
            .collect();
        let unique_external_uris = uri_interner.len();

        Ok(Self {
            inner,
            refs,
            dirs,
            v2_meta_inline,
            has_external_meta,
            has_v3_root,
            unique_external_uris,
            manifest_remote: is_remote_uri(manifest_uri),
            config,
        })
    }

    /// Number of entries parsed from `"refs"`.
    pub fn ref_count(&self) -> usize {
        self.refs.len()
    }

    /// Number of distinct external backing URIs after `Arc<str>` interning.
    pub fn unique_external_uris(&self) -> usize {
        self.unique_external_uris
    }

    /// Underlying store handle.
    pub fn inner(&self) -> &S {
        &self.inner
    }

    /// Policy configuration this store was opened with.
    pub fn config(&self) -> &VirtualStoreConfig {
        &self.config
    }

    /// Open the Zarr hierarchy directly from inline v2 metadata when possible (0 extra requests),
    /// falling back to [`ZarrHierarchy::open`] if `.zmetadata` is explicit, v3 `zarr.json` is
    /// present, or metadata entries live at external URIs.
    pub async fn open_hierarchy(&self) -> Result<ZarrHierarchy, VirtualStoreError> {
        if !self.has_v3_root
            && !self.has_external_meta
            && !self.refs.contains_key(".zmetadata")
            && !self.v2_meta_inline.is_empty()
        {
            return ZarrHierarchy::from_v2_meta_entries(
                self.v2_meta_inline.iter().map(|(k, v)| (k.as_str(), v)),
            );
        }
        ZarrHierarchy::open(self).await
    }

    fn synthesize_v2_consolidated(&self) -> Option<Vec<u8>> {
        if self.has_v3_root || self.has_external_meta || self.v2_meta_inline.is_empty() {
            return None;
        }
        let mut meta = serde_json::Map::with_capacity(self.v2_meta_inline.len());
        for (k, v) in &self.v2_meta_inline {
            meta.insert(k.clone(), v.clone());
        }
        let doc = serde_json::json!({
            "zarr_consolidated_format": 1,
            "metadata": Value::Object(meta),
        });
        serde_json::to_vec(&doc).ok()
    }
}

impl<S: ZarrStore> VirtualChunkResolver for KerchunkStore<S> {
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<ChunkLocation>, VirtualStoreError>> {
        let trimmed = key.trim_start_matches('/');
        let loc = self.clone_location_capped(trimmed, key);
        Box::pin(async move { loc })
    }

    fn resolve_chunks<'a>(
        &'a self,
        keys: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Option<ChunkLocation>>, VirtualStoreError>> {
        let out: Result<Vec<Option<ChunkLocation>>, VirtualStoreError> = keys
            .iter()
            .map(|k| self.clone_location_capped(k.trim_start_matches('/'), k))
            .collect();
        Box::pin(async move { out })
    }
}

impl<S: ZarrStore> KerchunkStore<S> {
    /// Clone the location for a full-chunk read (`resolve_chunk(s)`), refusing an inline payload
    /// over the read cap *before* copying it, so oversized inline keys never allocate per batch.
    fn clone_location_capped(
        &self,
        trimmed: &str,
        logical_key: &str,
    ) -> Result<Option<ChunkLocation>, VirtualStoreError> {
        match self.refs.get(trimmed) {
            Some(ChunkLocation::Inline(b)) if b.len() > self.config.max_chunk_bytes => {
                Err(VirtualStoreError::ChunkTooLarge {
                    chunk_key: logical_key.to_string(),
                    bytes: b.len(),
                    cap: self.config.max_chunk_bytes,
                })
            }
            other => Ok(other.cloned()),
        }
    }

    /// Single-key target resolution. Deliberately *not* capped here: the per-read cap applies to
    /// the bytes a read returns (enforced by the `fetch_target_*` helpers), so `size()` and small
    /// `get_range()` calls on a large inline chunk behave like they do in the other stores.
    fn resolve_target(&self, trimmed: &str) -> Result<Option<ChunkTarget>, VirtualStoreError> {
        if let Some(loc) = self.refs.get(trimmed) {
            return Ok(Some(ChunkTarget::from(loc.clone())));
        }
        if trimmed == ".zmetadata" {
            return Ok(self.synthesize_v2_consolidated().map(ChunkTarget::Inline));
        }
        Ok(None)
    }

    fn prepare_read<'a>(
        &'a self,
        key: &'a str,
    ) -> (
        &'a dyn ZarrStore,
        &'a str,
        impl std::future::Future<Output = Result<Option<ChunkTarget>, VirtualStoreError>> + 'a,
    ) {
        let trimmed = key.trim_start_matches('/');
        let target = self.resolve_target(trimmed);
        (&self.inner, trimmed, std::future::ready(target))
    }
}

impl<S: ZarrStore> ZarrStore for KerchunkStore<S> {
    crate::impl_store_forwarding!(inner; resolved_key);
    crate::impl_resolved_reads!();

    /// Remote when either the backing store is remote or the manifest itself was loaded from a
    /// remote URI: a remote manifest may never name local files, whatever the backend claims.
    fn is_remote_store(&self) -> bool {
        self.manifest_remote || self.inner.is_remote_store()
    }

    fn max_chunk_bytes(&self) -> usize {
        self.config.max_chunk_bytes
    }

    fn check_external_uri(&self, uri: &str) -> Result<(), VirtualStoreError> {
        authorize_endpoint(&self.config, self.is_remote_store(), uri)?;
        self.inner.check_external_uri(uri)
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, VirtualStoreError>> {
        Box::pin(async move {
            self.check_external_uri(uri)?;
            check_external_range_batch(self.config.max_chunk_bytes, uri, ranges)?;
            self.inner.get_external_ranges(uri, ranges).await
        })
    }

    fn get_external_object<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, VirtualStoreError>> {
        Box::pin(async move {
            self.check_external_uri(uri)?;
            self.inner.get_external_object(uri, max_bytes).await
        })
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, VirtualStoreError>> {
        let norm = prefix.trim_matches('/');
        let entries = self.dirs.get(norm).cloned();
        Box::pin(async move { Ok(entries) })
    }

    fn virtual_resolver(&self) -> Option<&dyn VirtualChunkResolver> {
        Some(self)
    }
}

/// Returns `true` if the URL path (ignoring `?query` and `#fragment`) points to a Kerchunk JSON
/// manifest (excluding Zarr v3's `zarr.json` root descriptor).
pub fn is_kerchunk_json_path(uri: &str) -> bool {
    let base = uri.split(['?', '#']).next().unwrap_or(uri).trim();
    let lower = base.to_ascii_lowercase();
    lower.ends_with(".json") && !lower.ends_with("/zarr.json") && lower != "zarr.json"
}

fn is_metadata_key(key: &str) -> bool {
    matches!(
        key,
        ".zgroup" | ".zarray" | ".zattrs" | ".zmetadata" | "zarr.json"
    ) || key.ends_with("/.zgroup")
        || key.ends_with("/.zarray")
        || key.ends_with("/.zattrs")
        || key.ends_with("/.zmetadata")
        || key.ends_with("/zarr.json")
}

fn record_dir_ancestors(key: &str, dirs: &mut BTreeMap<String, BTreeSet<String>>) {
    let parts: Vec<&str> = key.split('/').filter(|p| !p.is_empty()).collect();
    for depth in 0..parts.len() {
        let parent = parts[..depth].join("/");
        dirs.entry(parent)
            .or_default()
            .insert(parts[depth].to_string());
    }
}

fn parse_ref_entry(
    key: &str,
    val: &Value,
    manifest_uri: &str,
    templates: &KerchunkMap<String, String>,
    interner: &mut KerchunkMap<String, Arc<str>>,
    budget: &mut ExpansionBudget,
) -> Result<ChunkLocation, VirtualStoreError> {
    match val {
        Value::String(s) => {
            if let Some(b64) = s.strip_prefix("base64:") {
                let decoded = decode_base64_str(b64, key)?;
                Ok(ChunkLocation::Inline(decoded))
            } else {
                Ok(ChunkLocation::Inline(s.as_bytes().to_vec()))
            }
        }
        Value::Array(arr) => match arr.len() {
            1 => {
                let raw_uri = arr[0].as_str().ok_or_else(|| VirtualStoreError::BadField {
                    field: "refs",
                    detail: format!("reference URI at {key:?} must be a string"),
                })?;
                let expanded = expand_templates(raw_uri, templates, key, budget)?;
                let resolved = resolve_target_uri(manifest_uri, &expanded)?;
                Ok(ChunkLocation::WholeObject {
                    uri: intern_uri(interner, resolved),
                })
            }
            3 => {
                let raw_uri = arr[0].as_str().ok_or_else(|| VirtualStoreError::BadField {
                    field: "refs",
                    detail: format!("reference URI at {key:?} must be a string"),
                })?;
                let offset = arr[1].as_u64().ok_or_else(|| VirtualStoreError::BadField {
                    field: "refs",
                    detail: format!("byte offset at {key:?} must be a non-negative integer"),
                })?;
                let length = arr[2].as_u64().ok_or_else(|| VirtualStoreError::BadField {
                    field: "refs",
                    detail: format!("byte length at {key:?} must be a non-negative integer"),
                })?;
                if offset.checked_add(length).is_none() {
                    return Err(VirtualStoreError::BadField {
                        field: "refs",
                        detail: format!("byte range {offset}+{length} at {key:?} overflows u64"),
                    });
                }
                let expanded = expand_templates(raw_uri, templates, key, budget)?;
                let resolved = resolve_target_uri(manifest_uri, &expanded)?;
                Ok(ChunkLocation::ByteRange {
                    uri: intern_uri(interner, resolved),
                    offset,
                    length,
                })
            }
            len => Err(VirtualStoreError::BadField {
                field: "refs",
                detail: format!(
                    "reference list at {key:?} has length {len}; expected [uri] or [uri, offset, length]"
                ),
            }),
        },
        Value::Object(_) if is_metadata_key(key) => {
            let bytes = serde_json::to_vec(val)?;
            Ok(ChunkLocation::Inline(bytes))
        }
        _ => Err(VirtualStoreError::BadField {
            field: "refs",
            detail: format!("unsupported reference value at {key:?}"),
        }),
    }
}

fn decode_base64_str(raw: &str, key: &str) -> Result<Vec<u8>, VirtualStoreError> {
    if !raw.bytes().any(|b| b.is_ascii_whitespace()) {
        return base64::engine::general_purpose::STANDARD
            .decode(raw)
            .map_err(|e| VirtualStoreError::BadField {
                field: "refs",
                detail: format!("invalid base64 payload at {key:?}: {e}"),
            });
    }
    let clean: String = raw.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    base64::engine::general_purpose::STANDARD
        .decode(&clean)
        .map_err(|e| VirtualStoreError::BadField {
            field: "refs",
            detail: format!("invalid base64 payload at {key:?}: {e}"),
        })
}

/// Byte budget for `{{template}}` expansion: per target URI and cumulative across a manifest.
#[derive(Debug)]
struct ExpansionBudget {
    per_target: usize,
    remaining: usize,
    cap: usize,
}

impl ExpansionBudget {
    /// Reserve room for appending `add` bytes to a target currently `cur` bytes long.
    fn reserve(&mut self, cur: usize, add: usize) -> Result<(), VirtualStoreError> {
        let next = cur.saturating_add(add);
        if next > self.per_target {
            return Err(VirtualStoreError::CapExceeded {
                kind: "kerchunk_target_uri_bytes",
                computed: next,
                cap: self.per_target,
            });
        }
        if add > self.remaining {
            return Err(VirtualStoreError::CapExceeded {
                kind: "kerchunk_expanded_bytes",
                computed: self.cap.saturating_sub(self.remaining).saturating_add(add),
                cap: self.cap,
            });
        }
        self.remaining -= add;
        Ok(())
    }
}

fn expand_templates(
    input: &str,
    templates: &KerchunkMap<String, String>,
    key: &str,
    budget: &mut ExpansionBudget,
) -> Result<String, VirtualStoreError> {
    if !input.contains("{{") {
        // Literal targets obey the same per-target cap as template-expanded ones.
        if input.len() > budget.per_target {
            return Err(VirtualStoreError::CapExceeded {
                kind: "kerchunk_target_uri_bytes",
                computed: input.len(),
                cap: budget.per_target,
            });
        }
        return Ok(input.to_string());
    }
    let mut out = String::new();
    let mut rest = input;
    while let Some(start) = rest.find("{{") {
        budget.reserve(out.len(), start)?;
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 2..];
        let Some(end) = after_open.find("}}") else {
            return Err(VirtualStoreError::BadField {
                field: "refs",
                detail: format!("unclosed template '{{{{' in reference at {key:?}"),
            });
        };
        let tmpl_name = after_open[..end].trim();
        let Some(tmpl_val) = templates.get(tmpl_name) else {
            return Err(VirtualStoreError::BadField {
                field: "refs",
                detail: format!("unknown template key {tmpl_name:?} in reference at {key:?}"),
            });
        };
        // Check the budget *before* growing the buffer.
        budget.reserve(out.len(), tmpl_val.len())?;
        out.push_str(tmpl_val);
        rest = &after_open[end + 2..];
    }
    budget.reserve(out.len(), rest.len())?;
    out.push_str(rest);
    Ok(out)
}

fn intern_uri(interner: &mut KerchunkMap<String, Arc<str>>, uri: String) -> Arc<str> {
    if let Some(existing) = interner.get(&uri) {
        return Arc::clone(existing);
    }
    let arc: Arc<str> = Arc::from(uri.as_str());
    interner.insert(uri, Arc::clone(&arc));
    arc
}

/// Resolve a relative target path against `manifest_uri` without letting remote manifests resolve
/// absolute local paths (`/...`, `file://...`) into remote URLs.
pub fn resolve_target_uri(manifest_uri: &str, target: &str) -> Result<String, VirtualStoreError> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err(VirtualStoreError::BadField {
            field: "refs",
            detail: "empty external target URI in Kerchunk reference".into(),
        });
    }
    // Any explicit URI scheme or absolute filesystem / VSI path passes through untouched so
    // `is_local_or_non_remote_uri` & `check_uri_allowed` can enforce SSRF rules accurately.
    if trimmed.contains("://") || trimmed.starts_with('/') {
        return Ok(trimmed.to_string());
    }

    if let Some(base) = classify_uri_base(manifest_uri)
        && let Some(resolved) = resolve_against_base(base, trimmed)
    {
        return Ok(resolved);
    }

    // Relative local filesystem manifest path: resolve relative to parent directory.
    let (target_path, target_suffix) = match trimmed.find(['?', '#']) {
        Some(idx) => (&trimmed[..idx], &trimmed[idx..]),
        None => (trimmed, ""),
    };
    let manifest_base = manifest_uri
        .split(['?', '#'])
        .next()
        .unwrap_or(manifest_uri)
        .trim();
    let parent = match manifest_base.rfind('/') {
        Some(idx) => &manifest_base[..=idx],
        None => "",
    };
    let norm = normalize_rel_segments(parent.trim_matches('/'), target_path, false);
    Ok(format!("{norm}{target_suffix}"))
}

impl<S: ZarrStore> KerchunkStore<S> {
    /// Expected Zarr version (`V2` unless a v3 `zarr.json` was embedded).
    pub fn version(&self) -> ZarrVersion {
        if self.has_v3_root {
            ZarrVersion::V3
        } else {
            ZarrVersion::V2
        }
    }
}

#[cfg(test)]
mod tests;
