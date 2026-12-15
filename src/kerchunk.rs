//! Kerchunk v1 JSON reference store reader (`version: 1`).
//!
//! Reads Kerchunk / fsspec `ReferenceFileSystem` JSON manifests into [`KerchunkStore`], so
//! virtual NetCDF-4 / HDF5 / GeoTIFF-backed Zarr datasets can be read without `libhdf5` or any
//! cloud SDK.
//!
//! Supported: inline strings, `base64:` payloads, `[uri]` whole-object and `[uri, offset, length]`
//! byte-range references, `templates` expansion (`{{name}}`), and relative target URIs resolved
//! against the manifest location.
//!
//! Metadata written by `zarr-python` may hold the bare `NaN` / `Infinity` / `-Infinity` tokens of
//! Python's `json` module. They are accepted in `.zgroup` / `.zarray` / `.zattrs` / `zarr.json`
//! documents (and in object-valued metadata references), decode to the strings `"NaN"` /
//! `"Infinity"` / `"-Infinity"` in the typed metadata, and are served back byte for byte.

use std::collections::HashMap as KerchunkMap;
use std::collections::{BTreeMap, BTreeSet};
use std::future::{self, Future};
use std::sync::{Arc, OnceLock};

use base64::Engine as _;
use bytes::Bytes;
use serde_json::Value;

use crate::accounting::{ParsedBudget, arc_str_bytes, hashmap_table_bytes, value_heap_bytes};
use crate::error::{Error, ErrorKind};
use crate::hierarchy::{ArrayRef, ZarrHierarchy, unsupported_version};
use crate::limits::ReadLimits;
use crate::meta::{ChunkKeyEncoding, ZarrVersion};
use crate::policy::{AuthorizedUri, EndpointPolicy};
use crate::read::{
    ReadCtx, VirtualParts, get_external_ranges_via, get_external_via, get_many_via, get_ranges_via,
    get_via,
};
use crate::store::{
    ByteRange, ChunkLocation, ChunkResolver, GetOptions, GetResult, MaybeSend, Origin, Store,
};
use crate::text::normalize_path_segments as normalize_rel_segments;
use crate::uri::{classify_uri_base, classify_uri_scheme, is_remote_uri, resolve_against_base};

/// Where a manifest keeps its Zarr metadata, which decides how [`KerchunkStore::open_hierarchy`]
/// opens it.
#[derive(Debug)]
enum MetaMode {
    /// Only inline v2 documents (`.zgroup` / `.zarray` / `.zattrs`): the hierarchy opens with
    /// zero reads and `.zmetadata` is synthesized once and cached.
    InlineV2 {
        entries: Vec<(String, Value)>,
        consolidated: OnceLock<Bytes>,
    },
    /// A root v3 `zarr.json`.
    V3Root,
    /// Some metadata lives outside the manifest (or is an explicit `.zmetadata` / nested v3
    /// document): open by probing like any store.
    External,
}

/// A virtual Zarr store backed by a parsed Kerchunk v1 JSON reference manifest.
///
/// Inline payloads stay resident (cheaply shared [`Bytes`]); external `[uri]` / `[uri, off, len]`
/// references share interned target URIs and are read through `inner`'s
/// [`Store::get_external`] / [`Store::get_external_ranges`] once the [`EndpointPolicy`]
/// authorizes them. Keys the manifest does not list are holes.
///
/// Call [`Self::open_hierarchy`] (async and fallible, because non-inline metadata may require
/// store reads) to inspect arrays and groups. By contrast,
/// `IcechunkStore::hierarchy` is synchronous and infallible because Icechunk snapshots already
/// carry the full hierarchy at open time.
pub struct KerchunkStore<S> {
    inner: S,
    refs: KerchunkMap<String, ChunkLocation>,
    meta: MetaMode,
    unique_external_uris: usize,
    retained_base_bytes: usize,
    manifest_origin: Origin,
    policy: EndpointPolicy,
    limits: ReadLimits,
}

impl<S> KerchunkStore<S> {
    /// Estimated metadata bytes retained in memory by this store (parsed references, interned
    /// target URIs, inline payloads, and any synthesized consolidated metadata).
    pub fn retained_metadata_bytes(&self) -> usize {
        let consolidated = match &self.meta {
            MetaMode::InlineV2 { consolidated, .. } => consolidated.get().map_or(0, Bytes::len),
            MetaMode::V3Root | MetaMode::External => 0,
        };
        self.retained_base_bytes.saturating_add(consolidated)
    }
}

impl<S> std::fmt::Debug for KerchunkStore<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KerchunkStore")
            .field("refs", &self.refs.len())
            .field("unique_external_uris", &self.unique_external_uris)
            .field("retained_metadata_bytes", &self.retained_metadata_bytes())
            .field("manifest_origin", &self.manifest_origin)
            .field("policy", &self.policy)
            .finish_non_exhaustive()
    }
}

type TargetResolverFn =
    std::panic::AssertUnwindSafe<Box<dyn Fn(&str, &str) -> Result<String, Error> + Send + Sync>>;

/// Configures and parses a [`KerchunkStore`]; see [`KerchunkStore::builder`].
pub struct KerchunkBuilder<S> {
    inner: S,
    manifest_uri: Option<String>,
    policy: EndpointPolicy,
    limits: ReadLimits,
    target_resolver: Option<TargetResolverFn>,
}

impl<S> std::fmt::Debug for KerchunkBuilder<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KerchunkBuilder")
            .field("manifest_uri", &self.manifest_uri)
            .field("policy", &self.policy)
            .field("limits", &self.limits)
            .field("has_target_resolver", &self.target_resolver.is_some())
            .finish_non_exhaustive()
    }
}

impl<S: Store> KerchunkStore<S> {
    /// Start configuring a store whose external targets are read through `inner`.
    ///
    /// ```
    /// use zarr_virtual::{EndpointPolicy, KerchunkStore, MemoryStore};
    ///
    /// let manifest = br#"{"version":1,"refs":{"a/0":["https://cdn.example/x.bin",0,4]}}"#;
    /// let store = KerchunkStore::builder(MemoryStore::new())
    ///     .manifest_uri("https://cdn.example/refs/m.json")
    ///     .endpoints(EndpointPolicy::default())
    ///     .parse(manifest)?;
    /// assert_eq!(store.ref_count(), 1);
    /// # Ok::<(), zarr_virtual::Error>(())
    /// ```
    pub fn builder(inner: S) -> KerchunkBuilder<S> {
        KerchunkBuilder {
            inner,
            manifest_uri: None,
            policy: EndpointPolicy::default(),
            limits: ReadLimits::default(),
            target_resolver: None,
        }
    }
}

impl<S: Store> KerchunkBuilder<S> {
    /// Where the manifest was loaded from. Relative targets resolve against it, and a remote
    /// manifest makes the store [`Origin::Remote`] whatever `inner` reports.
    #[must_use]
    pub fn manifest_uri(mut self, uri: impl Into<String>) -> Self {
        self.manifest_uri = Some(uri.into());
        self
    }

    /// The policy every external target must pass (default: [`EndpointPolicy::default`]).
    #[must_use]
    pub fn endpoints(mut self, policy: EndpointPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Size limits for the manifest, template expansion, and reads.
    #[must_use]
    pub fn limits(mut self, limits: ReadLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Override how external target URIs are resolved after `{{template}}` expansion and before
    /// target normalization/interning.
    ///
    /// The hook receives `(manifest_uri, expanded_target)` and returns the resolved target URI.
    /// When unset, [`resolve_target_uri`] is used.
    #[must_use]
    pub fn target_resolver<F>(mut self, resolver: F) -> Self
    where
        F: Fn(&str, &str) -> Result<String, Error> + Send + Sync + 'static,
    {
        self.target_resolver = Some(std::panic::AssertUnwindSafe(Box::new(resolver)));
        self
    }

    /// Parse the manifest `json`. Performs no I/O.
    pub fn parse(mut self, json: &[u8]) -> Result<KerchunkStore<S>, Error> {
        match self.target_resolver.take() {
            Some(hook) => self.parse_inner(json, true, |manifest_uri, target| {
                hook(manifest_uri, target)
            }),
            None => self.parse_inner(json, false, resolve_target_uri),
        }
    }

    /// Parse the manifest `json` using `resolver` to resolve each external target URI after
    /// `{{template}}` expansion and before target interning.
    ///
    /// Unlike [`Self::target_resolver`], `resolver` may borrow local state without requiring
    /// `'static`, `Send`, or `Sync`.
    pub fn parse_with_target_resolver<F>(
        mut self,
        json: &[u8],
        resolver: F,
    ) -> Result<KerchunkStore<S>, Error>
    where
        F: FnMut(&str, &str) -> Result<String, Error>,
    {
        self.target_resolver = None;
        self.parse_inner(json, true, resolver)
    }

    fn parse_inner<F>(
        self,
        json: &[u8],
        custom_resolver: bool,
        mut resolve_target: F,
    ) -> Result<KerchunkStore<S>, Error>
    where
        F: FnMut(&str, &str) -> Result<String, Error>,
    {
        let Self {
            inner,
            manifest_uri,
            policy,
            limits,
            target_resolver: _,
        } = self;
        let manifest_uri = manifest_uri.unwrap_or_default();
        if json.len() > limits.max_kerchunk_manifest_bytes() {
            return Err(Error::limit(
                "Kerchunk manifest bytes",
                json.len() as u64,
                limits.max_kerchunk_manifest_bytes() as u64,
            ));
        }
        // Bare `NaN` / `Infinity` / `-Infinity` (Python's `json.dump`) are tolerated, but only
        // inside object-valued metadata references, which are re-serialized with them intact.
        let (root, non_finite) = crate::json_lenient::from_slice_marked(json)?;
        let obj = root
            .as_object()
            .ok_or_else(|| Error::invalid_metadata("Kerchunk manifest must be a JSON object"))?;

        match obj.get("version") {
            Some(Value::Number(n)) => match n.as_u64() {
                Some(1) => {}
                Some(other) => return Err(unsupported_version(other)),
                None => {
                    return Err(Error::invalid_metadata(format!(
                        "Kerchunk manifest version must be integer 1, got {n}"
                    )));
                }
            },
            Some(other) => {
                return Err(Error::invalid_metadata(format!(
                    "Kerchunk manifest version must be integer 1, got {other}"
                )));
            }
            None => {
                return Err(Error::invalid_metadata(
                    "Kerchunk manifest is missing \"version\"",
                ));
            }
        }

        let mut templates: KerchunkMap<String, String> = KerchunkMap::default();
        if let Some(tval) = obj.get("templates")
            && !tval.is_null()
        {
            let tobj = tval.as_object().ok_or_else(|| {
                Error::invalid_metadata("Kerchunk templates must be a JSON object")
            })?;
            for (k, v) in tobj {
                let Some(s) = v.as_str().filter(|_| non_finite.count(v) == 0) else {
                    return Err(Error::invalid_metadata(format!(
                        "template {k:?} value must be a JSON string"
                    )));
                };
                templates.insert(k.clone(), s.to_string());
            }
        }

        if let Some(gen_val) = obj.get("gen")
            && !gen_val.is_null()
        {
            match gen_val.as_array() {
                Some(arr) if arr.is_empty() => {}
                Some(arr) => {
                    return Err(Error::new(
                        ErrorKind::Unsupported,
                        format!(
                            "Kerchunk v1 \"gen\" references ({} entries) are not supported",
                            arr.len()
                        ),
                    ));
                }
                None => {
                    return Err(Error::invalid_metadata(format!(
                        "Kerchunk manifest \"gen\" must be a JSON array, got {gen_val}"
                    )));
                }
            }
        }

        let refs_obj = obj
            .get("refs")
            .and_then(Value::as_object)
            .ok_or_else(|| Error::invalid_metadata("Kerchunk manifest is missing \"refs\""))?;

        let mut parsed_budget = ParsedBudget::new(
            "parsed Kerchunk metadata bytes",
            limits.max_parsed_metadata_bytes(),
        );
        parsed_budget.try_charge(
            std::mem::size_of::<KerchunkMap<String, ChunkLocation>>()
                .saturating_add(std::mem::size_of::<MetaMode>()),
        )?;

        let mut uri_interner: KerchunkMap<String, Arc<str>> = KerchunkMap::default();
        let mut refs_charged_cap = refs_obj.len();
        parsed_budget.try_charge_opt(hashmap_table_bytes::<String, ChunkLocation>(
            refs_charged_cap,
        ))?;
        let mut refs: KerchunkMap<String, ChunkLocation> =
            KerchunkMap::with_capacity_and_hasher(refs_obj.len(), Default::default());
        if refs.capacity() > refs_charged_cap {
            parsed_budget.try_charge_opt(hashmap_table_bytes::<String, ChunkLocation>(
                refs.capacity() - refs_charged_cap,
            ))?;
            refs_charged_cap = refs.capacity();
        }
        let mut v2_inline: Vec<(String, Value)> = Vec::new();
        let mut v2_inline_bytes = 0usize;
        let mut v2_inline_charged_cap = 0usize;
        let mut external_meta = false;
        let mut v3_root = false;
        let mut budget = ExpansionBudget {
            per_target: limits.max_kerchunk_target_uri_bytes(),
            remaining: limits.max_kerchunk_expanded_bytes(),
            cap: limits.max_kerchunk_expanded_bytes(),
        };

        for (raw_key, raw_val) in refs_obj {
            let trimmed_key = raw_key.trim_start_matches('/');
            if trimmed_key.is_empty() {
                continue;
            }
            if refs.contains_key(trimmed_key) {
                return Err(Error::invalid_metadata(format!(
                    "duplicate Kerchunk reference {trimmed_key:?} after path normalization"
                )));
            }
            parsed_budget.try_charge(trimmed_key.len())?;
            let key = trimmed_key.to_string();
            v3_root |= key == "zarr.json";

            let loc = parse_ref_entry(
                &key,
                raw_val,
                &manifest_uri,
                &templates,
                &mut uri_interner,
                &mut budget,
                &mut parsed_budget,
                &non_finite,
                custom_resolver,
                &mut resolve_target,
            )?;

            if is_metadata_key(&key) {
                let name = key.rsplit('/').next().unwrap_or(&key);
                match (&loc, name) {
                    (ChunkLocation::Inline(bytes), ".zgroup" | ".zarray" | ".zattrs") => {
                        let v = crate::json_lenient::from_slice(bytes).map_err(|e| {
                            Error::invalid_metadata(format!("invalid JSON metadata for {key:?}"))
                                .with_source(e)
                        })?;
                        let entry_extra = key
                            .len()
                            .checked_add(value_heap_bytes(&v).unwrap_or(usize::MAX));
                        parsed_budget.try_charge_opt(entry_extra)?;
                        v2_inline_bytes =
                            v2_inline_bytes.saturating_add(entry_extra.unwrap_or(usize::MAX));
                        v2_inline.push((key.clone(), v));
                        if v2_inline.capacity() > v2_inline_charged_cap {
                            let cap_delta = (v2_inline.capacity() - v2_inline_charged_cap)
                                .checked_mul(std::mem::size_of::<(String, Value)>());
                            parsed_budget.try_charge_opt(cap_delta)?;
                            v2_inline_bytes =
                                v2_inline_bytes.saturating_add(cap_delta.unwrap_or(usize::MAX));
                            v2_inline_charged_cap = v2_inline.capacity();
                        }
                    }
                    (ChunkLocation::Inline(_), ".zmetadata") if key == ".zmetadata" => {}
                    _ => external_meta = true,
                }
            }

            refs.insert(key, loc);
            if refs.capacity() > refs_charged_cap {
                parsed_budget.try_charge_opt(hashmap_table_bytes::<String, ChunkLocation>(
                    refs.capacity() - refs_charged_cap,
                ))?;
                refs_charged_cap = refs.capacity();
            }
        }

        let (meta, retained_base_bytes) = if v3_root {
            (
                MetaMode::V3Root,
                parsed_budget.used().saturating_sub(v2_inline_bytes),
            )
        } else if external_meta {
            (
                MetaMode::External,
                parsed_budget.used().saturating_sub(v2_inline_bytes),
            )
        } else {
            (
                MetaMode::InlineV2 {
                    entries: v2_inline,
                    consolidated: OnceLock::new(),
                },
                parsed_budget.used(),
            )
        };

        Ok(KerchunkStore {
            inner,
            refs,
            meta,
            unique_external_uris: uri_interner.len(),
            retained_base_bytes,
            manifest_origin: if is_remote_uri(&manifest_uri) {
                Origin::Remote
            } else {
                Origin::Local
            },
            policy,
            limits,
        })
    }
}

impl<S: Store> KerchunkStore<S> {
    /// Index one array's canonical chunk keys for repeated coordinate batches.
    ///
    /// Pass an array from [`Self::open_hierarchy`]. Building the index scans the refs
    /// once and stores one numeric key and borrowed location per matching chunk.
    /// Returns [`ErrorKind::InvalidInput`] if the array rank differs from `N`.
    pub fn coordinate_index<'a, const N: usize>(
        &'a self,
        array: ArrayRef<'a>,
    ) -> Result<KerchunkIndex<'a, N>, Error> {
        array.validate_rank(N)?;
        let mut chunks = KerchunkMap::new();
        for (key, loc) in &self.refs {
            let suffix = if array.path().is_empty() {
                key.as_str()
            } else if let Some(rest) = key
                .strip_prefix(array.path())
                .and_then(|s| s.strip_prefix('/'))
            {
                rest
            } else {
                continue;
            };
            if let Some(index) = canonical_coords(suffix, array.chunk_key) {
                chunks.insert(index, loc);
            }
        }
        Ok(KerchunkIndex { array, chunks })
    }

    /// Number of entries parsed from `"refs"`.
    #[inline]
    pub fn ref_count(&self) -> usize {
        self.refs.len()
    }

    /// Number of distinct external target URIs after interning.
    #[inline]
    pub fn unique_external_uris(&self) -> usize {
        self.unique_external_uris
    }

    /// The store external targets are read through.
    #[inline]
    pub fn inner(&self) -> &S {
        &self.inner
    }

    /// The endpoint policy applied to external targets.
    #[inline]
    pub fn policy(&self) -> &EndpointPolicy {
        &self.policy
    }

    /// The read limits.
    #[inline]
    pub fn limits(&self) -> &ReadLimits {
        &self.limits
    }

    /// Expected Zarr version: `V3` when the manifest embeds a root `zarr.json`, else `V2`.
    #[inline]
    pub fn version(&self) -> ZarrVersion {
        match self.meta {
            MetaMode::V3Root => ZarrVersion::V3,
            _ => ZarrVersion::V2,
        }
    }

    /// Open the Zarr hierarchy: with zero reads when every metadata document is inline v2,
    /// otherwise by probing this store like any other.
    ///
    /// Note that this method is `async` and fallible (unlike `IcechunkStore::hierarchy`, which
    /// is synchronous because the snapshot already holds every node's metadata).
    pub async fn open_hierarchy(&self) -> Result<ZarrHierarchy, Error> {
        if let MetaMode::InlineV2 { entries, .. } = &self.meta
            && !entries.is_empty()
            && !self.refs.contains_key(".zmetadata")
        {
            return ZarrHierarchy::from_v2_meta_entries(
                entries.iter().map(|(k, v)| (k.as_str(), v)),
                0,
                &self.limits,
            );
        }
        ZarrHierarchy::open(self, &self.limits).await
    }

    /// `.zmetadata` synthesized from inline v2 documents (lazily computed once and cached).
    fn synthesize_v2_consolidated(&self) -> Result<Option<Bytes>, Error> {
        let MetaMode::InlineV2 {
            entries,
            consolidated,
        } = &self.meta
        else {
            return Ok(None);
        };
        if entries.is_empty() {
            return Ok(None);
        }
        if let Some(cached) = consolidated.get() {
            return Ok(Some(cached.clone()));
        }
        // Each document is spliced in as its original text (validated when the manifest was
        // parsed), so what a reader finds in `.zmetadata` is what the individual key serves:
        // bare `NaN` / `Infinity` stay numbers and big integers keep every digit.
        let raw: BTreeMap<&str, &Bytes> = entries
            .iter()
            .filter_map(|(k, _)| match self.refs.get(k) {
                Some(ChunkLocation::Inline(bytes)) => Some((k.as_str(), bytes)),
                _ => None,
            })
            .collect();
        const PREFIX: &[u8] = br#"{"metadata":{"#;
        const SUFFIX: &[u8] = br#"},"zarr_consolidated_format":1}"#;
        let encoded_entries: Vec<(String, &Bytes)> = raw
            .into_iter()
            .map(|(k, bytes)| (Value::from(k).to_string(), bytes))
            .collect();
        let mut total_len = PREFIX.len().checked_add(SUFFIX.len());
        for (i, (enc_k, bytes)) in encoded_entries.iter().enumerate() {
            total_len = total_len
                .and_then(|n| n.checked_add(usize::from(i > 0)))
                .and_then(|n| n.checked_add(enc_k.len()))
                .and_then(|n| n.checked_add(1))
                .and_then(|n| n.checked_add(bytes.len()));
        }
        if let Some(cap) = self.limits.max_parsed_metadata_bytes() {
            let next = total_len.and_then(|len| self.retained_base_bytes.checked_add(len));
            if next.is_none_or(|n| n > cap) {
                return Err(Error::limit(
                    "parsed Kerchunk metadata bytes",
                    u64::try_from(next.unwrap_or(usize::MAX)).unwrap_or(u64::MAX),
                    u64::try_from(cap).unwrap_or(u64::MAX),
                )
                .with_key(".zmetadata"));
            }
        }
        let capacity = total_len.unwrap_or(0);
        let bytes = consolidated.get_or_init(|| {
            let mut doc = Vec::with_capacity(capacity);
            doc.extend_from_slice(PREFIX);
            for (i, (enc_k, bytes)) in encoded_entries.iter().enumerate() {
                if i > 0 {
                    doc.push(b',');
                }
                doc.extend_from_slice(enc_k.as_bytes());
                doc.push(b':');
                doc.extend_from_slice(bytes);
            }
            doc.extend_from_slice(SUFFIX);
            Bytes::from(doc)
        });
        Ok(Some(bytes.clone()))
    }

    fn lookup(&self, key: &str) -> Result<Option<ChunkLocation>, Error> {
        let trimmed = key.trim_start_matches('/');
        if let Some(loc) = self.refs.get(trimmed) {
            return Ok(Some(loc.clone()));
        }
        if trimmed == ".zmetadata" {
            return self
                .synthesize_v2_consolidated()
                .map(|opt| opt.map(ChunkLocation::Inline));
        }
        Ok(None)
    }
}

/// Borrowed, rank-specific index built by [`KerchunkStore::coordinate_index`].
#[derive(Debug)]
pub struct KerchunkIndex<'a, const N: usize> {
    array: ArrayRef<'a>,
    chunks: KerchunkMap<[u64; N], &'a ChunkLocation>,
}

impl<const N: usize> KerchunkIndex<'_, N> {
    /// Replace `out` with locations in input order, retaining duplicates and holes
    /// (`None`). Invalid coordinates return [`ErrorKind::InvalidInput`].
    /// Discard partial output on error.
    /// Reusing a sufficiently large output buffer requires no allocations.
    pub fn resolve_coords_batch(
        &self,
        coords: &[[u64; N]],
        out: &mut Vec<Option<ChunkLocation>>,
    ) -> Result<(), Error> {
        out.clear();
        out.reserve(coords.len());
        for index in coords {
            self.array.validate_bounds(index)?;
            out.push(self.chunks.get(index).map(|&loc| loc.clone()));
        }
        Ok(())
    }
}

// Only accept spellings that ChunkKeyEncoding::key could emit. In particular,
// "+1" and "01" are distinct Kerchunk keys and must never shadow "1".
fn canonical_coords<const N: usize>(suffix: &str, encoding: ChunkKeyEncoding) -> Option<[u64; N]> {
    let mut index = [0; N];
    let (tail, sep) = match encoding {
        ChunkKeyEncoding::Default { .. } if N == 0 => return (suffix == "c").then_some(index),
        ChunkKeyEncoding::V2 { .. } if N == 0 => return (suffix == "0").then_some(index),
        ChunkKeyEncoding::Default { separator } => (
            suffix.strip_prefix('c')?.strip_prefix(separator)?,
            separator,
        ),
        ChunkKeyEncoding::V2 { separator } => (suffix, separator),
    };
    let mut parts = tail.split(sep);
    for c in &mut index {
        let part = parts.next()?;
        if part.starts_with('+') || (part.len() > 1 && part.starts_with('0')) {
            return None;
        }
        *c = part.parse().ok()?;
    }
    parts.next().is_none().then_some(index)
}

/// Resolution never rejects: limits apply to what a read materialises.
impl<S: Store> ChunkResolver for KerchunkStore<S> {
    fn resolve<'a>(
        &'a self,
        key: &'a str,
    ) -> impl Future<Output = Result<Option<ChunkLocation>, Error>> + MaybeSend {
        future::ready(self.lookup(key))
    }

    fn resolve_many<'a>(
        &'a self,
        keys: &'a [&'a str],
    ) -> impl Future<Output = Result<Vec<Option<ChunkLocation>>, Error>> + MaybeSend {
        let locs: Result<Vec<_>, _> = keys.iter().map(|k| self.lookup(k)).collect();
        future::ready(locs)
    }
}

impl<S: Store> VirtualParts for KerchunkStore<S> {
    type Backing = S;
    fn ctx(&self) -> ReadCtx<'_, S> {
        ReadCtx {
            backing: &self.inner,
            origin: self.origin(),
            policy: &self.policy,
            limits: &self.limits,
        }
    }
}

impl<S: Store> Store for KerchunkStore<S> {
    fn get<'a>(
        &'a self,
        key: &'a str,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        get_via(self, key, opts)
    }

    /// Remote when the manifest was loaded from a remote URI or `inner` is remote: a remote
    /// manifest may never name local files, whatever the backend claims.
    fn origin(&self) -> Origin {
        if self.manifest_origin == Origin::Remote || self.inner.origin() == Origin::Remote {
            Origin::Remote
        } else {
            Origin::Local
        }
    }

    fn get_ranges<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [ByteRange],
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<Vec<Bytes>>, Error>> + MaybeSend {
        get_ranges_via(self, key, ranges, opts)
    }

    fn get_many<'a>(
        &'a self,
        keys: &'a [&'a str],
        concurrency: usize,
    ) -> impl Future<Output = Result<Vec<Option<Bytes>>, Error>> + MaybeSend {
        get_many_via(self, keys, concurrency)
    }

    /// Immediate leaf objects and sub-directories under `prefix`, sorted.
    ///
    /// Reflects all keys present in the manifest's `refs` (metadata and chunks), matching
    /// `fsspec`'s `ReferenceFileSystem.ls`. Computed on demand from `refs` without eagerly
    /// materializing a directory index at parse time. A manifest is a complete listing, so an
    /// unknown prefix is empty rather than unlistable.
    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> impl Future<Output = Result<Option<Vec<String>>, Error>> + MaybeSend {
        let norm = prefix.trim_matches('/');
        let mut names = BTreeSet::new();
        for key in self.refs.keys() {
            let rest = if norm.is_empty() {
                key.as_str()
            } else if let Some(r) = key.strip_prefix(norm).and_then(|s| s.strip_prefix('/')) {
                r
            } else {
                continue;
            };
            if let Some(first) = rest.split('/').next()
                && !first.is_empty()
            {
                names.insert(first.to_string());
            }
        }
        let entries: Vec<String> = names.into_iter().collect();
        future::ready(Ok(Some(entries)))
    }

    fn get_external<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        get_external_via(self, uri, opts)
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        ranges: &'a [ByteRange],
    ) -> impl Future<Output = Result<Option<Vec<Bytes>>, Error>> + MaybeSend {
        get_external_ranges_via(self, uri, ranges)
    }
}

/// Whether the URL path (ignoring `?query` and `#fragment`) names a Kerchunk JSON manifest rather
/// than a Zarr v3 `zarr.json` document.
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

#[allow(clippy::too_many_arguments)]
fn parse_ref_entry<F>(
    key: &str,
    val: &Value,
    manifest_uri: &str,
    templates: &KerchunkMap<String, String>,
    interner: &mut KerchunkMap<String, Arc<str>>,
    budget: &mut ExpansionBudget,
    parsed_budget: &mut ParsedBudget,
    non_finite: &crate::json_lenient::NonFinite,
    custom_resolver: bool,
    resolve_target: &mut F,
) -> Result<ChunkLocation, Error>
where
    F: FnMut(&str, &str) -> Result<String, Error>,
{
    if !val.is_object() && non_finite.count(val) > 0 {
        return Err(Error::invalid_metadata(format!(
            "unsupported reference value at {key:?}: bare NaN/Infinity is not a reference"
        )));
    }
    match val {
        Value::String(s) => {
            if let Some(b64) = s.strip_prefix("base64:") {
                let mut decoded = decode_base64_str(b64, key)?;
                decoded.shrink_to_fit();
                parsed_budget.try_charge(decoded.capacity())?;
                Ok(ChunkLocation::Inline(Bytes::from(decoded)))
            } else {
                parsed_budget.try_charge(s.len())?;
                Ok(ChunkLocation::Inline(Bytes::copy_from_slice(s.as_bytes())))
            }
        }
        Value::Array(arr) => match arr.len() {
            1 => {
                let raw_uri = arr[0].as_str().ok_or_else(|| {
                    Error::invalid_metadata(format!("reference URI at {key:?} must be a string"))
                })?;
                let expanded = expand_templates(raw_uri, templates, key, budget)?;
                let resolved = resolve_and_check_target(
                    manifest_uri,
                    &expanded,
                    custom_resolver.then_some(budget.per_target),
                    resolve_target,
                )?;
                Ok(ChunkLocation::External {
                    uri: intern_uri(interner, resolved, parsed_budget)?,
                    range: None,
                })
            }
            3 => {
                let raw_uri = arr[0].as_str().ok_or_else(|| {
                    Error::invalid_metadata(format!("reference URI at {key:?} must be a string"))
                })?;
                let offset = arr[1].as_u64().ok_or_else(|| {
                    Error::invalid_metadata(format!(
                        "byte offset at {key:?} must be a non-negative integer"
                    ))
                })?;
                let length = arr[2].as_u64().ok_or_else(|| {
                    Error::invalid_metadata(format!(
                        "byte length at {key:?} must be a non-negative integer"
                    ))
                })?;
                let range = ByteRange::new(offset, length).map_err(|_| {
                    Error::invalid_metadata(format!(
                        "byte range {offset}+{length} at {key:?} overflows u64"
                    ))
                })?;
                let expanded = expand_templates(raw_uri, templates, key, budget)?;
                let resolved = resolve_and_check_target(
                    manifest_uri,
                    &expanded,
                    custom_resolver.then_some(budget.per_target),
                    resolve_target,
                )?;
                Ok(ChunkLocation::External {
                    uri: intern_uri(interner, resolved, parsed_budget)?,
                    range: Some(range),
                })
            }
            len => Err(Error::invalid_metadata(format!(
                "reference list at {key:?} has length {len}; expected [uri] or [uri, offset, length]"
            ))),
        },
        Value::Object(_) if is_metadata_key(key) => {
            let mut bytes = non_finite.to_vec(val)?;
            bytes.shrink_to_fit();
            parsed_budget.try_charge(bytes.capacity())?;
            Ok(ChunkLocation::Inline(Bytes::from(bytes)))
        }
        _ => Err(Error::invalid_metadata(format!(
            "unsupported reference value at {key:?}"
        ))),
    }
}

fn resolve_and_check_target<F>(
    manifest_uri: &str,
    expanded: &str,
    resolved_cap: Option<usize>,
    resolve_target: &mut F,
) -> Result<String, Error>
where
    F: FnMut(&str, &str) -> Result<String, Error>,
{
    let resolved = resolve_target(manifest_uri, expanded)?;
    if resolved.trim().is_empty() {
        return Err(Error::invalid_metadata(
            "empty external target URI in Kerchunk reference",
        ));
    }
    if let Some(cap) = resolved_cap
        && resolved.len() > cap
    {
        return Err(Error::limit(
            "Kerchunk target URI bytes",
            resolved.len() as u64,
            cap as u64,
        ));
    }
    Ok(resolved)
}

fn decode_base64_str(raw: &str, key: &str) -> Result<Vec<u8>, Error> {
    if !raw.bytes().any(|b| b.is_ascii_whitespace()) {
        return base64::engine::general_purpose::STANDARD
            .decode(raw)
            .map_err(|e| {
                Error::invalid_metadata(format!("invalid base64 payload at {key:?}: {e}"))
            });
    }
    let clean: String = raw.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    base64::engine::general_purpose::STANDARD
        .decode(&clean)
        .map_err(|e| Error::invalid_metadata(format!("invalid base64 payload at {key:?}: {e}")))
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
    fn reserve(&mut self, cur: usize, add: usize) -> Result<(), Error> {
        let next = cur.saturating_add(add);
        if next > self.per_target {
            return Err(Error::limit(
                "Kerchunk target URI bytes",
                next as u64,
                self.per_target as u64,
            ));
        }
        if add > self.remaining {
            return Err(Error::limit(
                "Kerchunk template expansion bytes",
                self.cap.saturating_sub(self.remaining).saturating_add(add) as u64,
                self.cap as u64,
            ));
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
) -> Result<String, Error> {
    if !input.contains("{{") {
        // Literal targets obey the same per-target cap as template-expanded ones.
        if input.len() > budget.per_target {
            return Err(Error::limit(
                "Kerchunk target URI bytes",
                input.len() as u64,
                budget.per_target as u64,
            ));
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
            return Err(Error::invalid_metadata(format!(
                "unclosed template '{{{{' in reference at {key:?}"
            )));
        };
        let tmpl_name = after_open[..end].trim();
        let Some(tmpl_val) = templates.get(tmpl_name) else {
            return Err(Error::invalid_metadata(format!(
                "unknown template key {tmpl_name:?} in reference at {key:?}"
            )));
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

fn intern_uri(
    interner: &mut KerchunkMap<String, Arc<str>>,
    uri: String,
    parsed_budget: &mut ParsedBudget,
) -> Result<Arc<str>, Error> {
    if let Some(existing) = interner.get(&uri) {
        return Ok(Arc::clone(existing));
    }
    parsed_budget.try_charge_opt(arc_str_bytes(&uri))?;
    let arc: Arc<str> = Arc::from(uri.as_str());
    interner.insert(uri, Arc::clone(&arc));
    Ok(arc)
}

/// Resolve a Kerchunk reference `target` relative to `manifest_uri` per RFC 3986 without letting
/// remote manifests rewrite absolute local paths (`/...`, `file://...`) into remote URLs.
///
/// Targets that already carry an explicit URI scheme (`<scheme>://...`) or start with `/` pass
/// through unchanged (after trimming) so [`EndpointPolicy::authorize`] can enforce origin and SSRF
/// rules on them.
///
/// ```
/// use zarr_virtual::resolve_target_uri;
///
/// assert_eq!(
///     resolve_target_uri("https://cdn.example/refs/manifest.json", "../data/a.nc").unwrap(),
///     "https://cdn.example/data/a.nc"
/// );
/// assert_eq!(
///     resolve_target_uri("https://cdn.example/refs/manifest.json", "/etc/passwd").unwrap(),
///     "/etc/passwd"
/// );
/// ```
pub fn resolve_target_uri(manifest_uri: &str, target: &str) -> Result<String, Error> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err(Error::invalid_metadata(
            "empty external target URI in Kerchunk reference",
        ));
    }
    // Any explicit URI scheme or absolute filesystem / VSI path passes through untouched so
    // `is_remote_uri` and `EndpointPolicy::authorize` can enforce origin and SSRF rules accurately.
    // Network-path references (`//host/path`) are resolved against HTTP(S) bases per RFC 3986 §5.2
    // and otherwise pass through untouched.
    if classify_uri_scheme(trimmed).is_some()
        || (trimmed.starts_with('/') && !trimmed.starts_with("//"))
    {
        return Ok(trimmed.to_string());
    }

    if let Some(base) = classify_uri_base(manifest_uri)
        && let Some(resolved) = resolve_against_base(base, trimmed)
    {
        return Ok(resolved);
    }

    if trimmed.starts_with("//") {
        return Ok(trimmed.to_string());
    }

    // Relative local filesystem manifest path: resolve relative to parent directory, or preserve
    // the manifest filename for query-only / fragment-only targets per RFC 3986 §5.2.2.
    let (target_path, target_suffix) = match trimmed.find(['?', '#']) {
        Some(idx) => (&trimmed[..idx], &trimmed[idx..]),
        None => (trimmed, ""),
    };
    let manifest_trimmed = manifest_uri.trim();
    let manifest_no_frag = manifest_trimmed
        .split('#')
        .next()
        .unwrap_or(manifest_trimmed);
    let (manifest_base, manifest_query) = match manifest_no_frag.find('?') {
        Some(idx) => (&manifest_no_frag[..idx], Some(&manifest_no_frag[idx..])),
        None => (manifest_no_frag, None),
    };
    if target_path.is_empty() {
        let norm = normalize_rel_segments("", manifest_base, false);
        let q = if target_suffix.starts_with('?') {
            ""
        } else {
            manifest_query.unwrap_or("")
        };
        return Ok(format!("{norm}{q}{target_suffix}"));
    }
    let parent = match manifest_base.rfind('/') {
        Some(idx) => &manifest_base[..=idx],
        None => "",
    };
    let norm = normalize_rel_segments(parent.trim_matches('/'), target_path, false);
    Ok(format!("{norm}{target_suffix}"))
}

#[cfg(test)]
mod tests;
