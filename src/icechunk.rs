//! Pure-Rust, `#![forbid(unsafe_code)]` Icechunk repository reader (spec `v1` and `v2`).
//!
//! Reads versioned Icechunk Zarr v3 repositories (branch / tag / snapshot refs) directly over a
//! [`Store`], without the `icechunk` engine crate or an Arrow / FlexBuffers runtime:
//!
//! - Parses Icechunk's 39-byte binary file header (`ICE🧊CHUNK` magic, spec version, file type,
//!   compression) and decodes `Snapshot`, `Manifest`, and v2 `Repo` FlatBuffer tables with
//!   strictly bounds-checked safe slice access.
//! - Resolves branch tips (`refs/branch.<name>/ref.json`, or the lexicographically first sequence
//!   file found with [`Store::list_dir`]), tags (`refs/tag.<name>/ref.json`), and v2
//!   consolidated `repo` objects.
//! - Lazily fetches and caches only the `manifests/<id>` objects whose extents overlap requested
//!   chunks, and routes inline payloads, native `chunks/<id>` slices and external virtual chunks
//!   through the shared read pipeline, enforcing the repository's `virtual_chunk_containers` and
//!   the [`EndpointPolicy`]. Icechunk's URL-encoded `file://` locations are percent-decoded once,
//!   so [`Store::get_external`] always sees a literal filesystem path.
//! - With `icechunk-dictionaries`, decodes spec-v2 compressed virtual chunk locations
//!   (`ChunkRef.compressed_location`). Icechunk 2.x writes these by default from 1000 virtual
//!   refs per manifest, with one Zstd frame per ref compressed against the manifest's trained
//!   `location_dictionary`. Dictionary size, frame window, decoded length (1024 bytes, as in
//!   Icechunk) and total decoding work are all capped.
//! - Serves each node's `zarr.json` from the snapshot's `user_data` without re-serializing
//!   numbers (arrays keep the original bytes, with only missing required keys spliced in).

use std::borrow::{Borrow, Cow};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;
use std::future::Future;
#[cfg(feature = "icechunk-dictionaries")]
use std::io::Read as _;
use std::str::FromStr;
use std::sync::{Arc, Mutex};

use blosc_decode::zstd;
use bytes::Bytes;
use futures_util::stream::{self, StreamExt};
use serde_json::Value;

use crate::accounting::{
    BTREE_ENTRY_OVERHEAD, ParsedBudget, arc_str_bytes, array_meta_heap_bytes,
    group_meta_heap_bytes, hashmap_table_bytes, vec_table_bytes,
};
use crate::error::{Error, ErrorKind};
use crate::flatbuffers::{FbError, FbTable, FlexKeyScan, FlexRef, read_u32_le, read_u64_le};
use crate::hierarchy::{ZarrHierarchy, ZarrNode, unsupported_version};
use crate::limits::ReadLimits;
use crate::meta::{ArrayMeta, ChunkKeyEncoding, GroupMeta};
use crate::policy::{AuthorizedUri, EndpointPolicy, uri_prefix_matches};
use crate::read::{
    ReadCtx, VirtualParts, get_external_ranges_via, get_external_via, get_many_via, get_ranges_via,
    get_via,
};
use crate::store::{
    ByteRange, ChunkLocation, ChunkResolver, ChunkValidator, GetOptions, GetResult, MaybeSend,
    Origin, Store,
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
/// Crockford-Base32 length of a 12-byte Icechunk object id.
const SNAPSHOT_ID_LEN: usize = 20;

/// Cap on a `refs/**/ref.json` object (a tiny JSON document naming one snapshot id).
const MAX_REF_JSON_BYTES: usize = 64 * 1024;
/// Cap on a repository `config.yaml`.
const MAX_CONFIG_YAML_BYTES: usize = 4 * 1024 * 1024;

// ============================================================================
// Validated identifiers
// ============================================================================

/// A validated Icechunk branch or tag name.
///
/// Icechunk itself is permissive: spec-v2 repositories keep refs inside the `repo` object and
/// accept any string (`feature/x`, `rel/1.0`, `a..b`, `p%q`, ...), while spec-v1 repositories
/// store each ref as `refs/branch.<name>/ref.json` and refuse names containing `/`. A
/// [`RefName`] accepts every such name except shapes that are unsafe or ambiguous as a path:
///
/// - it must be 1 to 256 bytes long and free of control characters (including NUL);
/// - split on `/`, no segment may be empty (no leading or trailing `/`, no `//`), `.` or `..`.
///
/// Names that are only valid in spec-v2 repositories (containing `/` or `\`) are refused with
/// [`ErrorKind::InvalidInput`] when resolution falls back to spec-v1 `refs/` objects, so they can
/// never address a backing key outside the ref's own `refs/branch.<name>/` directory.
///
/// ```
/// use zarr_virtual::RefName;
///
/// assert_eq!(RefName::new("main").unwrap().as_str(), "main");
/// assert!(RefName::new("feature/x").is_ok());
/// assert!(RefName::new("rel/1.0").is_ok());
/// assert!(RefName::new("a..b").is_ok());
/// assert!(RefName::new("p%q").is_ok());
/// assert!(RefName::new("../../etc").is_err());
/// assert!(RefName::new("a//b").is_err());
/// assert!(RefName::new("/main").is_err());
/// assert!(RefName::new("a\0b").is_err());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RefName(String);

impl RefName {
    /// Validate `name`; [`ErrorKind::InvalidInput`] if it is unsafe.
    pub fn new(name: impl Into<String>) -> Result<Self, Error> {
        let name = name.into();
        if name.is_empty() || name.len() > 256 {
            return Err(Error::invalid_input(format!(
                "invalid Icechunk ref name {name:?}: expected 1..=256 bytes"
            )));
        }
        if name.chars().any(char::is_control) {
            return Err(Error::invalid_input(format!(
                "invalid Icechunk ref name {name:?}: contains control characters"
            )));
        }
        if name.split('/').any(|seg| matches!(seg, "" | "." | "..")) {
            return Err(Error::invalid_input(format!(
                "invalid Icechunk ref name {name:?}: empty, `.` or `..` path segment"
            )));
        }
        Ok(Self(name))
    }

    /// Whether this name can be stored as a spec-v1 `refs/<kind>.<name>/` object: a single path
    /// segment, with no `/` or `\` (Icechunk spec v1 refuses `/`; `\` is a separator on some
    /// filesystems).
    fn is_spec_v1_segment(&self) -> bool {
        !self.0.contains(['/', '\\'])
    }

    /// The name.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for RefName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for RefName {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        Self::new(s)
    }
}

impl AsRef<str> for RefName {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for RefName {
    #[inline]
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl TryFrom<&str> for RefName {
    type Error = Error;
    fn try_from(s: &str) -> Result<Self, Error> {
        Self::new(s)
    }
}

impl TryFrom<String> for RefName {
    type Error = Error;
    fn try_from(s: String) -> Result<Self, Error> {
        Self::new(s)
    }
}

/// A validated Icechunk snapshot id: 20 uppercase Crockford-Base32 characters (12 bytes).
///
/// ```
/// use zarr_virtual::SnapshotId;
///
/// assert!(SnapshotId::new("1CECHNKREP0F1RSTCMT0").is_ok());
/// assert!(SnapshotId::new("snap%201").is_err());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SnapshotId(String);

impl SnapshotId {
    /// Validate `id`; [`ErrorKind::InvalidInput`] unless it is 20 uppercase Crockford-Base32
    /// characters.
    pub fn new(id: impl Into<String>) -> Result<Self, Error> {
        let id = id.into();
        if id.len() != SNAPSHOT_ID_LEN || !id.bytes().all(|b| CROCKFORD.contains(&b)) {
            return Err(Error::invalid_input(format!(
                "invalid Icechunk snapshot id {id:?}: expected {SNAPSHOT_ID_LEN} uppercase Crockford-Base32 characters"
            )));
        }
        Ok(Self(id))
    }

    /// Encode a raw 12-byte Icechunk object id as a [`SnapshotId`] (20 uppercase Crockford-Base32
    /// characters).
    ///
    /// ```
    /// use zarr_virtual::SnapshotId;
    ///
    /// let id = SnapshotId::from_bytes([0u8; 12]);
    /// assert_eq!(id.as_str(), "00000000000000000000");
    /// ```
    pub fn from_bytes(bytes: [u8; 12]) -> Self {
        Self(encode_crockford(&bytes))
    }

    /// The id text.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<[u8; 12]> for SnapshotId {
    #[inline]
    fn from(bytes: [u8; 12]) -> Self {
        Self::from_bytes(bytes)
    }
}

impl fmt::Display for SnapshotId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for SnapshotId {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        Self::new(s)
    }
}

impl AsRef<str> for SnapshotId {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for SnapshotId {
    #[inline]
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl TryFrom<&str> for SnapshotId {
    type Error = Error;
    fn try_from(s: &str) -> Result<Self, Error> {
        Self::new(s)
    }
}

impl TryFrom<String> for SnapshotId {
    type Error = Error;
    fn try_from(s: String) -> Result<Self, Error> {
        Self::new(s)
    }
}

/// Which version of an Icechunk repository to open.
///
/// Displays as, and parses from, `branch:<name>`, `tag:<name>` or `snapshot:<id>`.
///
/// ```
/// use zarr_virtual::IcechunkRef;
///
/// let r: IcechunkRef = "tag:v1".parse().unwrap();
/// assert_eq!(r.to_string(), "tag:v1");
/// assert_eq!(IcechunkRef::main().to_string(), "branch:main");
/// assert!(!IcechunkRef::main().is_immutable());
/// assert!("branch:../x".parse::<IcechunkRef>().is_err());
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum IcechunkRef {
    /// The tip of the named branch.
    Branch(RefName),
    /// The snapshot the named tag points at.
    Tag(RefName),
    /// An explicit snapshot.
    Snapshot(SnapshotId),
}

impl IcechunkRef {
    /// The repository's default branch, `main`.
    pub fn main() -> Self {
        Self::Branch(RefName("main".to_string()))
    }

    /// Validate `name` and construct a [`Self::Branch`] ref.
    ///
    /// ```
    /// use zarr_virtual::IcechunkRef;
    ///
    /// let r = IcechunkRef::branch("dev").unwrap();
    /// assert_eq!(r.to_string(), "branch:dev");
    /// ```
    pub fn branch(name: impl Into<String>) -> Result<Self, Error> {
        Ok(Self::Branch(RefName::new(name)?))
    }

    /// Validate `name` and construct a [`Self::Tag`] ref.
    ///
    /// ```
    /// use zarr_virtual::IcechunkRef;
    ///
    /// let r = IcechunkRef::tag("v1").unwrap();
    /// assert_eq!(r.to_string(), "tag:v1");
    /// ```
    pub fn tag(name: impl Into<String>) -> Result<Self, Error> {
        Ok(Self::Tag(RefName::new(name)?))
    }

    /// Validate `id` and construct an explicit [`Self::Snapshot`] ref.
    ///
    /// ```
    /// use zarr_virtual::IcechunkRef;
    ///
    /// let r = IcechunkRef::snapshot("1CECHNKREP0F1RSTCMT0").unwrap();
    /// assert!(r.is_immutable());
    /// ```
    pub fn snapshot(id: impl Into<String>) -> Result<Self, Error> {
        Ok(Self::Snapshot(SnapshotId::new(id)?))
    }

    /// Whether this ref always resolves to the same snapshot (only explicit snapshot ids do;
    /// branches and tags can move).
    #[inline]
    pub fn is_immutable(&self) -> bool {
        matches!(self, Self::Snapshot(_))
    }
}

impl From<SnapshotId> for IcechunkRef {
    #[inline]
    fn from(id: SnapshotId) -> Self {
        Self::Snapshot(id)
    }
}

impl TryFrom<&str> for IcechunkRef {
    type Error = Error;
    fn try_from(s: &str) -> Result<Self, Error> {
        s.parse()
    }
}

impl TryFrom<String> for IcechunkRef {
    type Error = Error;
    fn try_from(s: String) -> Result<Self, Error> {
        s.parse()
    }
}

impl Default for IcechunkRef {
    fn default() -> Self {
        Self::main()
    }
}

impl fmt::Display for IcechunkRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Branch(b) => write!(f, "branch:{b}"),
            Self::Tag(t) => write!(f, "tag:{t}"),
            Self::Snapshot(s) => write!(f, "snapshot:{s}"),
        }
    }
}

impl FromStr for IcechunkRef {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        match s.split_once(':') {
            Some(("branch", name)) => Ok(Self::Branch(RefName::new(name)?)),
            Some(("tag", name)) => Ok(Self::Tag(RefName::new(name)?)),
            Some(("snapshot", id)) => Ok(Self::Snapshot(SnapshotId::new(id)?)),
            _ => Err(Error::invalid_input(format!(
                "invalid Icechunk ref {s:?}: expected branch:<name>, tag:<name> or snapshot:<id>"
            ))),
        }
    }
}

/// Encode raw bytes using unpadded uppercase Crockford Base32, matching `icechunk-format`.
pub(crate) fn encode_crockford(bytes: &[u8]) -> String {
    let mut out = String::with_capacity((bytes.len() * 8).div_ceil(5));
    let mut bit_buf: u32 = 0;
    let mut bits = 0u8;
    for &b in bytes {
        bit_buf = (bit_buf << 8) | u32::from(b);
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(CROCKFORD[((bit_buf >> bits) & 0x1F) as usize] as char);
        }
    }
    if bits > 0 {
        out.push(CROCKFORD[((bit_buf << (5 - bits)) & 0x1F) as usize] as char);
    }
    out
}

// ============================================================================
// Binary envelope
// ============================================================================

/// Minimum zstd window limit, so small caps still accept frames from streaming encoders.
const MIN_ZSTD_WINDOW_ALLOWANCE: usize = 8 * 1024 * 1024;
/// Preserve the original decoder's absolute window limit even for unbounded reads.
const MAX_ZSTD_WINDOW: usize = 128 * 1024 * 1024;

fn manifest_limit(observed: usize, cap: usize) -> Error {
    Error::limit(
        "decoded Icechunk metadata bytes",
        observed as u64,
        cap as u64,
    )
}

fn zstd_error(err: zstd::Error) -> Error {
    Error::invalid_metadata(format!("cannot decompress Icechunk metadata: {err}")).with_source(err)
}

/// Find the next frame boundary. Block sizes count encoded bytes except for RLE blocks,
/// whose body is one byte. The decoder validates the block contents and checksum.
fn zstd_frame_len(src: &[u8], header: zstd::FrameHeader) -> Result<usize, Error> {
    let malformed = || zstd_error(zstd::Error::Malformed);
    let mut rest = &src[header.header_len()..];
    loop {
        let (&[a, b, c], body) = rest.split_first_chunk::<3>().ok_or_else(malformed)?;
        let block = u32::from_le_bytes([a, b, c, 0]);
        let encoded = match (block >> 1) & 3 {
            0 | 2 => (block >> 3) as usize,
            1 => 1,
            _ => return Err(malformed()),
        };
        rest = body.get(encoded..).ok_or_else(malformed)?;
        if block & 1 != 0 {
            break;
        }
    }
    if header.has_checksum() {
        rest = rest.get(4..).ok_or_else(malformed)?;
    }
    Ok(src.len() - rest.len())
}

/// Icechunk writes one frame, sometimes without a content size. Charge any concatenated
/// frames to the same limit and never silently ignore a corrupt suffix.
fn zstd_decompress_capped(mut src: &[u8], cap: usize) -> Result<Vec<u8>, Error> {
    let window = cap.clamp(MIN_ZSTD_WINDOW_ALLOWANCE, MAX_ZSTD_WINDOW);
    let malformed = || zstd_error(zstd::Error::Malformed);
    let too_large = || manifest_limit(cap.saturating_add(1), cap);
    let allocation_error = |err: std::collections::TryReserveError| {
        Error::invalid_metadata(format!("cannot allocate Icechunk metadata buffer: {err}"))
            .with_source(err)
    };
    let mut scratch = zstd::ZstdScratch::new();
    let mut out = Vec::new();
    let mut written = 0usize;
    let mut saw_frame = false;
    while !src.is_empty() {
        let header = match zstd::validate_frame_header(src, usize::MAX) {
            Ok(header) => header,
            Err(zstd::Error::SkippableFrame) => {
                let (&size, rest) = src[4..].split_first_chunk::<4>().ok_or_else(malformed)?;
                src = rest
                    .get(u32::from_le_bytes(size) as usize..)
                    .ok_or_else(malformed)?;
                continue;
            }
            // A single-segment window is the content size, which may exceed usize on wasm32.
            Err(zstd::Error::WindowTooLarge) if src[4] & 0x20 != 0 => return Err(too_large()),
            Err(err) => return Err(zstd_error(err)),
        };
        saw_frame = true;
        if header
            .content_size()
            .is_some_and(|size| size > (cap - written) as u64)
        {
            return Err(too_large());
        }
        if header.window_size() > window as u64 {
            return Err(zstd_error(zstd::Error::WindowTooLarge));
        }
        let (frame, rest) = src.split_at(zstd_frame_len(src, header)?);
        src = rest;

        // blosc-decode reports OutputTooSmall for a size declaration alone. For declarations
        // larger than one full block, probe with a size-less header so only actual output can
        // drive growth. Keep the original window descriptor when present. A single-segment
        // frame can reference its entire output and already permits full-size blocks.
        const BLOCK_BYTES: usize = 128 * 1024;
        let declared = header.content_size().map(|size| size as usize);
        let mut probe = Vec::new();
        let mut size = out.len();
        if size == 0 {
            size = declared.unwrap_or(4096).min(BLOCK_BYTES).min(cap);
        }
        if declared.is_some_and(|n| n > BLOCK_BYTES && n > frame.len() && n > size - written) {
            // 0x88 encodes a 128 MiB window. validate_frame_header and the limit check above
            // have already established that the original single segment fits in that window.
            let wd = if frame[4] & 0x20 != 0 { 0x88 } else { frame[5] };
            probe
                .try_reserve_exact(frame.len())
                .map_err(allocation_error)?;
            probe.extend_from_slice(&frame[..4]);
            probe.extend_from_slice(&[frame[4] & 4, wd]); // preserve checksum flag
            probe.extend_from_slice(&frame[header.header_len()..]);
        }
        loop {
            out.try_reserve_exact(size - out.len())
                .map_err(allocation_error)?;
            out.resize(size, 0);
            // Always validate the original frame once the declared output fits.
            let input = if !probe.is_empty() && declared.is_some_and(|n| n > size - written) {
                &probe[..]
            } else {
                frame
            };
            match zstd::decompress_into(input, &mut out[written..], MAX_ZSTD_WINDOW, &mut scratch) {
                Ok(len) => {
                    if declared.is_some_and(|n| n != len) {
                        return Err(zstd_error(zstd::Error::ContentSizeMismatch));
                    }
                    written += len;
                    break;
                }
                Err(zstd::Error::OutputTooSmall) if size == cap => return Err(too_large()),
                Err(zstd::Error::OutputTooSmall) => size = size.saturating_mul(2).max(1).min(cap),
                Err(err) => return Err(zstd_error(err)),
            }
        }
    }
    if !saw_frame {
        return Err(malformed());
    }
    out.truncate(written);
    Ok(out)
}

/// Upper bound on the raw (on-disk) size of an Icechunk metadata object whose decoded payload is
/// capped at `max_decoded`: header plus payload plus worst-case Zstd framing overhead.
/// Overflow-safe for any `max_decoded`, including `usize::MAX`.
pub(crate) fn max_raw_object_bytes(max_decoded: usize) -> usize {
    max_decoded
        .saturating_add(max_decoded / 128)
        .saturating_add(HEADER_LEN + 1024)
}

/// Unwrap the 39-byte Icechunk binary file header and decompress Zstd payloads if configured.
///
/// `max_bytes` caps the decompressed payload size. Returns `(spec_version, payload)`.
pub(crate) fn unwrap_icechunk_file(
    raw: &[u8],
    expected_file_type: u8,
    max_bytes: usize,
) -> Result<(u8, Vec<u8>), Error> {
    if raw.len() < HEADER_LEN || !raw.starts_with(ICECHUNK_MAGIC) {
        return Err(Error::invalid_metadata(
            "missing or invalid ICECHUNK binary file header",
        ));
    }
    let spec_version = raw[ICECHUNK_MAGIC.len() + IMPL_NAME_LEN];
    if spec_version != 1 && spec_version != 2 {
        return Err(unsupported_version(u64::from(spec_version)));
    }
    let file_type = raw[ICECHUNK_MAGIC.len() + IMPL_NAME_LEN + 1];
    if file_type != expected_file_type {
        return Err(Error::invalid_metadata(format!(
            "expected Icechunk file type {expected_file_type}, got {file_type}"
        )));
    }
    let comp = raw[ICECHUNK_MAGIC.len() + IMPL_NAME_LEN + 2];
    let payload = &raw[HEADER_LEN..];
    let decoded = match comp {
        COMP_NONE => {
            if payload.len() > max_bytes {
                return Err(manifest_limit(payload.len(), max_bytes));
            }
            payload.to_vec()
        }
        COMP_ZSTD => zstd_decompress_capped(payload, max_bytes)?,
        other => {
            return Err(Error::unsupported(format!(
                "Icechunk compression id {other} (supported: none, zstd)"
            )));
        }
    };
    Ok((spec_version, decoded))
}

fn fb_err(detail: impl Into<String>) -> Error {
    Error::invalid_metadata(format!("malformed Icechunk FlatBuffer: {}", detail.into()))
}

impl From<FbError> for Error {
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

    fn may_contain_prefix(&self, prefix_coords: &[u32]) -> bool {
        if self.extents.is_empty() {
            return true;
        }
        if prefix_coords.len() > self.extents.len() {
            return false;
        }
        self.extents
            .iter()
            .zip(prefix_coords.iter())
            .all(|(&(from, to), &c)| c >= from && c < to)
    }
}

#[derive(Debug, Clone)]
enum DecodedChunkRef {
    Inline(Bytes),
    Native {
        /// Pre-formatted backing store key (`"chunks/<crockford-id>"`).
        key: Arc<str>,
        offset: u64,
        length: u64,
    },
    Virtual {
        location: Result<Arc<str>, Arc<Error>>,
        offset: u64,
        length: u64,
        checksum: Option<ChunkValidator>,
    },
}

/// Stack-inline chunk coordinate buffer for zero-allocation key parsing up to 8 dimensions.
enum CoordsBuf {
    Inline { buf: [u32; 8], len: usize },
    Heap(Vec<u32>),
}

impl CoordsBuf {
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

fn parse_chunk_suffix(suffix: &str, encoding: ChunkKeyEncoding, ndim: usize) -> Option<CoordsBuf> {
    let (tail, separator) = match encoding {
        ChunkKeyEncoding::Default { separator } => {
            if ndim == 0 {
                return (suffix == "c").then_some(CoordsBuf::Inline {
                    buf: [0; 8],
                    len: 0,
                });
            }
            let tail = suffix.strip_prefix('c')?.strip_prefix(separator)?;
            (tail, separator)
        }
        ChunkKeyEncoding::V2 { separator } => {
            if ndim == 0 {
                return (suffix == "0").then_some(CoordsBuf::Inline {
                    buf: [0; 8],
                    len: 0,
                });
            }
            (suffix, separator)
        }
    };
    let mut buf = [0u32; 8];
    let mut len = 0usize;
    let mut heap: Option<Vec<u32>> = None;
    for s in tail.split(separator) {
        if s.is_empty()
            || !s.bytes().all(|b| b.is_ascii_digit())
            || (s.len() > 1 && s.starts_with('0'))
        {
            return None;
        }
        let v = s.parse::<u32>().ok()?;
        if let Some(vec) = &mut heap {
            vec.push(v);
        } else if len < buf.len() {
            buf[len] = v;
            len += 1;
        } else {
            let mut vec = Vec::with_capacity(ndim.max(16));
            vec.extend_from_slice(&buf);
            vec.push(v);
            heap = Some(vec);
        }
    }
    let coords = match heap {
        Some(vec) => CoordsBuf::Heap(vec),
        None => CoordsBuf::Inline { buf, len },
    };
    (coords.as_slice().len() == ndim).then_some(coords)
}

fn format_chunk_suffix(coords: &[u32], encoding: ChunkKeyEncoding) -> String {
    match encoding {
        ChunkKeyEncoding::Default { separator } => {
            if coords.is_empty() {
                "c".to_string()
            } else {
                let mut out = String::from("c");
                for c in coords {
                    out.push(separator);
                    out.push_str(&c.to_string());
                }
                out
            }
        }
        ChunkKeyEncoding::V2 { separator } => {
            if coords.is_empty() {
                "0".to_string()
            } else {
                let mut out = String::new();
                for (i, c) in coords.iter().enumerate() {
                    if i > 0 {
                        out.push(separator);
                    }
                    out.push_str(&c.to_string());
                }
                out
            }
        }
    }
}

fn parse_coord_prefix(path: &str) -> Option<Vec<u32>> {
    if path.is_empty() {
        return Some(Vec::new());
    }
    let mut coords = Vec::new();
    for seg in path.split('/') {
        if seg.is_empty() || !seg.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        coords.push(seg.parse::<u32>().ok()?);
    }
    Some(coords)
}

/// One node of a snapshot: its synthesized `zarr.json` and what it is.
#[derive(Debug)]
struct SnapshotNode {
    zarr_json: Bytes,
    data: NodeData,
}

#[derive(Debug)]
enum NodeData {
    Group(GroupMeta),
    Array {
        meta: Box<ArrayMeta>,
        node_id: [u8; 8],
        manifests: Vec<ManifestRefEntry>,
        repeated_ids: bool,
    },
}

#[derive(Debug)]
struct ParsedSnapshot {
    snapshot_id: SnapshotId,
    nodes: BTreeMap<String, SnapshotNode>,
    retained_bytes: usize,
}

type NodeChunkMap = HashMap<[u8; 8], HashMap<Box<[u32]>, DecodedChunkRef>>;

/// Synthesize an array's `zarr.json` from its Icechunk `user_data`.
///
/// Icechunk itself serves `user_data` verbatim. To match it bit for bit (in particular, numbers
/// such as `123456789012345678901234567890`, or a 401-digit integer beyond the `f64` range, that
/// [`serde_json::Value`] cannot carry), the returned document is the original `user_data` text
/// with only the keys it lacks (`zarr_format`, `node_type`, `shape`, a scalar `chunk_grid`,
/// `dimension_names`) spliced in after the opening `{`. Empty `user_data` is synthesized from
/// scratch.
///
/// The text is validated with [`json_scan`](crate::json_scan) and only the structural members
/// are decoded; see [`structural_object`] for how `attributes` and extensions are handled.
fn synthesize_array_meta(
    user_data: &[u8],
    shape: &[u64],
    dim_names: Option<Vec<Option<String>>>,
) -> Result<(ArrayMeta, Bytes), Error> {
    let members = if user_data.is_empty() {
        Vec::new()
    } else {
        crate::json_scan::object_members(user_data)?
    };
    let mut obj = structural_object(&members, crate::meta::V3_ARRAY_KNOWN_FIELDS)?;
    let mut added: Vec<(&'static str, Value)> = Vec::new();
    if !obj.contains_key("zarr_format") {
        added.push(("zarr_format", serde_json::json!(3)));
    }
    if !obj.contains_key("node_type") {
        added.push(("node_type", serde_json::json!("array")));
    }
    let is_scalar = match obj.get("shape") {
        Some(s) => s.as_array().is_some_and(Vec::is_empty),
        None => {
            added.push(("shape", serde_json::json!(shape)));
            shape.is_empty()
        }
    };
    if !obj.contains_key("chunk_grid") && is_scalar {
        added.push((
            "chunk_grid",
            serde_json::json!({
                "name": "regular",
                "configuration": { "chunk_shape": [] }
            }),
        ));
    }
    if !obj.contains_key("dimension_names")
        && let Some(names) = dim_names
    {
        added.push(("dimension_names", serde_json::json!(names)));
    }
    for (k, v) in &added {
        obj.insert((*k).to_string(), v.clone());
    }
    let val = Value::Object(obj);
    let meta = ArrayMeta::from_v3_value(&val)?;
    let doc = if user_data.is_empty() {
        serde_json::to_vec(&val)?
    } else {
        splice_object_members(user_data, &added)?
    };
    Ok((meta, Bytes::from(doc)))
}

/// Decode the top-level `members` of a validated `zarr.json` into the [`Value`] object that
/// metadata validation inspects, without decoding user-controlled payloads:
///
/// - members named in `known` (other than `attributes`) are decoded strictly;
/// - `attributes` goes through [`decode_attributes`] (lossy only for unrepresentable values);
/// - any other member is an extension, reduced to what the extension check reads: an object
///   keeps only its `must_understand` member, anything else becomes `null`.
///
/// Duplicate keys resolve like `serde_json` (the last one wins).
fn structural_object(
    members: &[crate::json_scan::RawMember<'_>],
    known: &[&str],
) -> Result<serde_json::Map<String, Value>, Error> {
    let mut obj = serde_json::Map::new();
    for m in members {
        let v = if m.key == "attributes" {
            decode_attributes(m.value)?
        } else if known.contains(&m.key.as_str()) {
            serde_json::from_str(m.value)?
        } else if m.value.starts_with('{') {
            let ext = crate::json_scan::object_members(m.value.as_bytes())?;
            let mut stub = serde_json::Map::new();
            if let Some(mu) = ext.iter().rev().find(|e| e.key == "must_understand") {
                stub.insert("must_understand".into(), serde_json::from_str(mu.value)?);
            }
            Value::Object(stub)
        } else {
            Value::Null
        };
        obj.insert(m.key.clone(), v);
    }
    Ok(obj)
}

/// Decode a raw `attributes` value for the typed [`GroupMeta`] / [`ArrayMeta`] view.
///
/// An object yields an object whose members are decoded one by one; a member whose value
/// [`serde_json::Value`] cannot represent (a number beyond the `f64` range, such as `1e400`)
/// is left out of the typed view. The served `zarr.json` always keeps it verbatim. Any other
/// value is decoded as is (so `null` and malformed non-objects reach the usual validation).
fn decode_attributes(raw: &str) -> Result<Value, Error> {
    if !raw.starts_with('{') {
        return Ok(serde_json::from_str(raw)?);
    }
    let members = crate::json_scan::object_members(raw.as_bytes())?;
    Ok(Value::Object(decode_members_lossy(
        members.iter().map(|m| (m.key.as_str(), m.value)),
    )))
}

/// Decode `(key, raw value)` pairs (last duplicate wins), skipping values that
/// [`serde_json::Value`] cannot represent.
fn decode_members_lossy<'a>(
    members: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> serde_json::Map<String, Value> {
    let last: BTreeMap<&str, &str> = members.into_iter().collect();
    last.into_iter()
        .filter_map(|(k, raw)| Some((k.to_string(), serde_json::from_str(raw).ok()?)))
        .collect()
}

/// Insert `members` at the start of the JSON object `text` (already validated as an object),
/// leaving every original byte untouched.
fn splice_object_members(text: &[u8], members: &[(&str, Value)]) -> Result<Vec<u8>, Error> {
    let open = text
        .iter()
        .position(|&b| b == b'{')
        .ok_or_else(|| Error::invalid_metadata("Icechunk user_data must be a JSON object"))?;
    let (head, body) = text.split_at(open + 1);
    if members.is_empty() {
        return Ok(text.to_vec());
    }
    let body_is_empty = body
        .iter()
        .find(|b| !b.is_ascii_whitespace())
        .is_some_and(|&b| b == b'}');
    let mut out = Vec::with_capacity(text.len() + 64 * members.len());
    out.extend_from_slice(head);
    for (i, (k, v)) in members.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        serde_json::to_writer(&mut out, k)?;
        out.push(b':');
        serde_json::to_writer(&mut out, v)?;
    }
    if !body_is_empty {
        out.push(b',');
    }
    out.extend_from_slice(body);
    Ok(out)
}

/// Parse a group's Icechunk `user_data` into its [`GroupMeta`] and synthesized `zarr.json`.
///
/// The document is always `{"attributes":…,"node_type":"group","zarr_format":3}` (other
/// top-level members such as a stale `consolidated_metadata` are dropped, never even decoded:
/// the snapshot is the authoritative hierarchy), but attribute values are copied as their
/// original JSON text so big integers and other numbers keep their exact spelling. The typed
/// [`GroupMeta::attributes`] view follows [`decode_attributes`].
fn parse_group_meta(user_data: &[u8]) -> Result<(GroupMeta, Bytes), Error> {
    if user_data.is_empty() {
        let group = GroupMeta::default();
        return Ok((group, group_zarr_json(None)));
    }
    let members = crate::json_scan::object_members(user_data)?;
    let has = |k: &str| members.iter().any(|m| m.key == k);
    let is_zarr_v3_doc = has("zarr_format") || has("node_type") || has("attributes");
    if is_zarr_v3_doc {
        // Everything but `consolidated_metadata` (known, so never inspected) is structural.
        let rest: Vec<_> = members
            .iter()
            .filter(|m| m.key != "consolidated_metadata")
            .cloned()
            .collect();
        let val = Value::Object(structural_object(
            &rest,
            crate::meta::V3_GROUP_KNOWN_FIELDS,
        )?);
        crate::meta::check_zarr_format(&val, 3)?;
        if let Some(nt) = val.get("node_type")
            && nt.as_str() != Some("group")
        {
            return Err(Error::invalid_metadata(format!(
                "Icechunk group user_data has invalid node_type {nt}"
            )));
        }
        crate::meta::check_v3_group_extensions(&val)?;
        let attrs = crate::meta::parse_v3_attributes(&val)?;
        let raw_attrs = members
            .iter()
            .rev()
            .find(|m| m.key == "attributes")
            .map(|m| m.value)
            .filter(|raw| raw.starts_with('{'))
            .filter(|raw| {
                crate::json_scan::object_members(raw.as_bytes()).is_ok_and(|m| !m.is_empty())
            })
            .map(str::to_string);
        return Ok((GroupMeta::new(attrs), group_zarr_json(raw_attrs)));
    }
    let keep = |k: &str| !matches!(k, "zarr_format" | "node_type" | "consolidated_metadata");
    // Same top-level members (last duplicate wins, like `Value`), as unparsed JSON text.
    let raw: BTreeMap<&str, &str> = members
        .iter()
        .filter(|m| keep(&m.key))
        .map(|m| (m.key.as_str(), m.value))
        .collect();
    let attrs = decode_members_lossy(raw.iter().map(|(k, v)| (*k, *v)))
        .into_iter()
        .collect::<BTreeMap<_, _>>();
    let mut raw_attrs = String::from("{");
    for (k, v) in &raw {
        if raw_attrs.len() > 1 {
            raw_attrs.push(',');
        }
        raw_attrs.push_str(&serde_json::to_string(k)?);
        raw_attrs.push(':');
        raw_attrs.push_str(v);
    }
    raw_attrs.push('}');
    Ok((GroupMeta::new(attrs), group_zarr_json(Some(raw_attrs))))
}

/// A group `zarr.json` around `attributes` (raw JSON object text; `None` = `{}`).
fn group_zarr_json(attributes: Option<String>) -> Bytes {
    let attrs = attributes.as_deref().unwrap_or("{}");
    Bytes::from(format!(
        r#"{{"attributes":{attrs},"node_type":"group","zarr_format":3}}"#
    ))
}

#[cfg(test)]
fn parse_snapshot_bytes(raw: &[u8], max_bytes: usize) -> Result<ParsedSnapshot, Error> {
    let limits = ReadLimits::default().with_max_manifest_bytes(max_bytes);
    parse_snapshot_bytes_with_limits(raw, &limits, 0)
}

fn snapshot_node_retained_bytes(path: &str, node: &SnapshotNode) -> Option<usize> {
    let base = std::mem::size_of::<(String, SnapshotNode)>()
        .checked_add(BTREE_ENTRY_OVERHEAD)?
        .checked_add(path.len())?
        .checked_add(node.zarr_json.len())?;
    let payload = match &node.data {
        NodeData::Group(g) => group_meta_heap_bytes(g)?,
        NodeData::Array {
            meta, manifests, ..
        } => {
            let mut mbytes = vec_table_bytes::<ManifestRefEntry>(manifests.capacity())?;
            for m in manifests {
                mbytes = mbytes
                    .checked_add(m.manifest_id.capacity())?
                    .checked_add(vec_table_bytes::<(u32, u32)>(m.extents.capacity())?)?;
            }
            std::mem::size_of::<ArrayMeta>()
                .checked_add(array_meta_heap_bytes(meta)?)?
                .checked_add(mbytes)?
        }
    };
    base.checked_add(payload)
}

fn vcc_retained_bytes(vcc: &VccPolicy) -> Option<usize> {
    match vcc {
        VccPolicy::Undeclared => Some(0),
        VccPolicy::Declared(prefixes) => {
            let mut total = vec_table_bytes::<String>(prefixes.capacity())?;
            for p in prefixes {
                total = total.checked_add(p.capacity())?;
            }
            Some(total)
        }
    }
}

fn parse_snapshot_bytes_with_limits(
    raw: &[u8],
    limits: &ReadLimits,
    base_bytes: usize,
) -> Result<ParsedSnapshot, Error> {
    let (_, decoded) = unwrap_icechunk_file(raw, FILE_TYPE_SNAPSHOT, limits.max_manifest_bytes())?;
    let root = FbTable::root(&decoded)?;
    let id_bytes = root
        .get_bytes_inline::<12>(0)?
        .ok_or_else(|| fb_err("Snapshot missing id"))?;
    let snapshot_id = SnapshotId::from_bytes(id_bytes);

    let mut budget = ParsedBudget::new(
        "parsed Icechunk metadata bytes",
        limits.max_parsed_metadata_bytes(),
    );
    budget.try_charge(base_bytes)?;
    budget.try_charge(std::mem::size_of::<ZarrHierarchy>())?;
    budget.try_charge(snapshot_id.as_str().len())?;

    let mut nodes = BTreeMap::new();
    let node_tabs = root
        .get_table_vec_opt(2)?
        .ok_or_else(|| fb_err("Snapshot missing nodes"))?;
    if let Some(cap) = limits.max_snapshot_nodes()
        && node_tabs.len() > cap
    {
        return Err(Error::limit(
            "Icechunk snapshot nodes",
            u64::try_from(node_tabs.len()).unwrap_or(u64::MAX),
            u64::try_from(cap).unwrap_or(u64::MAX),
        ));
    }
    // Fail fast on huge/aliased node vectors before iterating by verifying minimum per-node
    // entry overhead fits within the budget.
    let min_node_entry = std::mem::size_of::<(String, SnapshotNode)>()
        .saturating_add(BTREE_ENTRY_OVERHEAD)
        .saturating_add(std::mem::size_of::<(String, ZarrNode)>())
        .saturating_add(BTREE_ENTRY_OVERHEAD);
    if let Some(cap) = limits.max_parsed_metadata_bytes() {
        let min_total = node_tabs
            .len()
            .checked_mul(min_node_entry)
            .and_then(|n| n.checked_add(budget.used()));
        if min_total.is_none_or(|t| t > cap) {
            return Err(Error::limit(
                "parsed Icechunk metadata bytes",
                u64::try_from(min_total.unwrap_or(usize::MAX)).unwrap_or(u64::MAX),
                u64::try_from(cap).unwrap_or(u64::MAX),
            ));
        }
    }

    let mut total_manifest_refs = 0usize;
    for node_tab in node_tabs {
        let node_tab = node_tab?;
        let node_id = node_tab
            .get_bytes_inline::<8>(0)?
            .ok_or_else(|| fb_err("NodeSnapshot missing id"))?;
        let raw_path = node_tab
            .get_str(1)?
            .ok_or_else(|| fb_err("NodeSnapshot missing path"))?;
        let trimmed_path = raw_path.trim_matches('/');
        if nodes.contains_key(trimmed_path) {
            return Err(fb_err(format!(
                "duplicate node path {trimmed_path:?} in snapshot"
            )));
        }
        // Charge path storage (for both `nodes` and `hierarchy`) before allocating owned Strings.
        budget.try_charge_mul(trimmed_path.len(), 2)?;
        let path = trimmed_path.to_string();
        let user_data = node_tab
            .get_bytes_vec(2)?
            .ok_or_else(|| fb_err("NodeSnapshot missing user_data"))?;
        let node = match node_tab.get_u8(3, 0)? {
            1 => {
                // NodeData::Array
                let arr_tab = node_tab
                    .get_table(4)?
                    .ok_or_else(|| fb_err("Array node missing node_data"))?;
                let shape_v2 = arr_tab.get_table_vec(3)?;
                let mut shape = if !shape_v2.is_empty() {
                    budget.try_charge_mul(shape_v2.len(), std::mem::size_of::<u64>())?;
                    let mut shape = Vec::with_capacity(shape_v2.len());
                    for ds in shape_v2 {
                        shape.push(ds?.get_u64(0, 0)?);
                    }
                    shape
                } else {
                    let s_bytes = arr_tab.get_struct_vec_bytes(0, 16)?;
                    let count = s_bytes.len() / 16;
                    budget.try_charge_mul(count, std::mem::size_of::<u64>())?;
                    let mut shape = Vec::with_capacity(count);
                    for chunk in s_bytes.as_chunks::<16>().0 {
                        shape.push(read_u64_le(chunk, 0)?);
                    }
                    shape
                };
                shape.shrink_to_fit();

                let dim_names_tabs = arr_tab.get_table_vec(1)?;
                let dim_names = if dim_names_tabs.is_empty() {
                    None
                } else {
                    budget.try_charge_mul(
                        dim_names_tabs.len(),
                        std::mem::size_of::<Option<String>>(),
                    )?;
                    let mut names = Vec::with_capacity(dim_names_tabs.len());
                    for dn in dim_names_tabs {
                        let s = dn?.get_str(0)?;
                        if let Some(s) = s {
                            budget.try_charge(s.len())?;
                            names.push(Some(s.to_string()));
                        } else {
                            names.push(None);
                        }
                    }
                    Some(names)
                };

                let mr_tabs = arr_tab.get_table_vec(2)?;
                total_manifest_refs =
                    total_manifest_refs
                        .checked_add(mr_tabs.len())
                        .ok_or_else(|| {
                            Error::limit(
                                "Icechunk snapshot manifest refs",
                                u64::MAX,
                                u64::try_from(
                                    limits.max_snapshot_manifest_refs().unwrap_or(usize::MAX),
                                )
                                .unwrap_or(u64::MAX),
                            )
                        })?;
                if let Some(cap) = limits.max_snapshot_manifest_refs()
                    && total_manifest_refs > cap
                {
                    return Err(Error::limit(
                        "Icechunk snapshot manifest refs",
                        u64::try_from(total_manifest_refs).unwrap_or(u64::MAX),
                        u64::try_from(cap).unwrap_or(u64::MAX),
                    ));
                }
                budget.try_charge_mul(mr_tabs.len(), std::mem::size_of::<ManifestRefEntry>())?;
                let mut manifests = Vec::with_capacity(mr_tabs.len());
                let mut ids = HashSet::new();
                let mut repeated_ids = false;
                for mr in mr_tabs {
                    let mr = mr?;
                    let mid_bytes = mr
                        .get_bytes_inline::<12>(0)?
                        .ok_or_else(|| fb_err("ManifestRef missing object_id"))?;
                    repeated_ids |= !ids.insert(mid_bytes);
                    let ex_raw = mr.get_struct_vec_bytes(1, 8)?;
                    let ex_count = ex_raw.len() / 8;
                    budget.try_charge(SNAPSHOT_ID_LEN)?;
                    budget.try_charge_mul(ex_count, std::mem::size_of::<(u32, u32)>())?;
                    let mut extents = Vec::with_capacity(ex_count);
                    for ex_bytes in ex_raw.as_chunks::<8>().0 {
                        extents.push((read_u32_le(ex_bytes, 0)?, read_u32_le(ex_bytes, 4)?));
                    }
                    manifests.push(ManifestRefEntry {
                        manifest_id: encode_crockford(&mid_bytes),
                        extents,
                    });
                }

                // Charge user_data before synthesizing zarr_json so aliased user_data cannot
                // amplify memory before the budget check.
                budget.try_charge(user_data.len())?;
                let (meta, zarr_json) = synthesize_array_meta(user_data, &shape, dim_names)?;
                let extra_json = zarr_json.len().saturating_sub(user_data.len());
                budget.try_charge(extra_json)?;
                let meta_heap = array_meta_heap_bytes(&meta);
                let node_fixed = std::mem::size_of::<(String, SnapshotNode)>()
                    .checked_add(BTREE_ENTRY_OVERHEAD)
                    .and_then(|n| n.checked_add(std::mem::size_of::<ArrayMeta>()))
                    .and_then(|n| n.checked_add(std::mem::size_of::<(String, ZarrNode)>()))
                    .and_then(|n| n.checked_add(BTREE_ENTRY_OVERHEAD));
                budget.try_charge_opt(node_fixed)?;
                // Account for both the SnapshotNode's ArrayMeta and the hierarchy's cloned copy
                // (minus the shape/dim_names already pre-charged once above).
                let precharged_dims = meta.dimension_names.as_ref().map_or(Some(0usize), |d| {
                    let vec_bytes = d.len().checked_mul(std::mem::size_of::<Option<String>>())?;
                    d.iter()
                        .flatten()
                        .try_fold(vec_bytes, |acc, s| acc.checked_add(s.len()))
                });
                let precharged = shape
                    .len()
                    .checked_mul(std::mem::size_of::<u64>())
                    .and_then(|s| precharged_dims.and_then(|d| s.checked_add(d)));
                let both_meta = meta_heap
                    .and_then(|h| h.checked_mul(2))
                    .and_then(|h| precharged.map(|p| h.saturating_sub(p)));
                budget.try_charge_opt(both_meta)?;
                SnapshotNode {
                    zarr_json,
                    data: NodeData::Array {
                        meta: Box::new(meta),
                        node_id,
                        manifests,
                        repeated_ids,
                    },
                }
            }
            2 => {
                // NodeData::Group
                let (group, zarr_json) = parse_group_meta(user_data)?;
                let node_fixed = std::mem::size_of::<(String, SnapshotNode)>()
                    .checked_add(BTREE_ENTRY_OVERHEAD)
                    .and_then(|n| n.checked_add(std::mem::size_of::<(String, ZarrNode)>()))
                    .and_then(|n| n.checked_add(BTREE_ENTRY_OVERHEAD))
                    .and_then(|n| n.checked_add(zarr_json.len()));
                budget.try_charge_opt(node_fixed)?;
                let both_group = group_meta_heap_bytes(&group).and_then(|h| h.checked_mul(2));
                budget.try_charge_opt(both_group)?;
                SnapshotNode {
                    zarr_json,
                    data: NodeData::Group(group),
                }
            }
            other => return Err(fb_err(format!("unexpected NodeData discriminant {other}"))),
        };
        nodes.insert(path, node);
    }

    Ok(ParsedSnapshot {
        snapshot_id,
        nodes,
        retained_bytes: budget.used(),
    })
}

/// `Manifest.compression_algorithm`: locations are plain `ChunkRef.location` strings.
const LOCATION_COMPRESSION_NONE: u8 = 0;
/// `Manifest.compression_algorithm`: `ChunkRef.compressed_location` holds a Zstd frame
/// compressed against `Manifest.location_dictionary` (the schema default).
const LOCATION_COMPRESSION_ZSTD_DICT: u8 = 1;
/// Longest virtual chunk location a compressed reference may decode to. Icechunk decompresses
/// into a buffer of exactly this size, so anything longer is unreadable there too.
#[cfg(feature = "icechunk-dictionaries")]
const MAX_COMPRESSED_LOCATION_BYTES: usize = 1024;
/// Largest accepted `Manifest.location_dictionary`. Icechunk trains 16 KiB dictionaries by
/// default (`dictionary_max_size_bytes`); Zstd's own trainer defaults to 110 KiB.
const MAX_LOCATION_DICTIONARY_BYTES: usize = 1024 * 1024;
/// Zstd window a compressed location may declare. A location is at most
/// [`MAX_COMPRESSED_LOCATION_BYTES`] long, so real frames need next to nothing; this is the
/// most a hostile frame can make the decoder buffer before its output is seen to be oversized.
#[cfg(feature = "icechunk-dictionaries")]
const MAX_LOCATION_WINDOW_BYTES: u64 = 1024 * 1024;
/// Decoding one location costs time proportional to the dictionary (the decoder is re-primed
/// with it for every frame), so a manifest may spend at most this many dictionary bytes per
/// byte of [`ReadLimits::max_manifest_bytes`] on distinct compressed locations. At the default
/// 32 MiB limit that is 16 GiB of priming: about a million distinct locations against a default
/// 16 KiB dictionary, more than a 32 MiB manifest can hold.
#[cfg(feature = "icechunk-dictionaries")]
const LOCATION_DICTIONARY_WORK_PER_MANIFEST_BYTE: u64 = 512;

/// Decoder for the `ChunkRef.compressed_location` fields of one spec-v2 manifest: each is a
/// Zstd frame compressed against the manifest-wide `location_dictionary`.
///
/// Every bound that untrusted input could push on is capped: the dictionary size, the frame's
/// window, the decoded length ([`MAX_COMPRESSED_LOCATION_BYTES`]) and the total priming work.
/// Identical compressed bytes (many chunks in one object) are decoded once and share an `Arc`.
#[cfg(feature = "icechunk-dictionaries")]
struct LocationDecoder<'a> {
    decoder: ruzstd::decoding::FrameDecoder,
    dictionary_id: u32,
    dictionary_len: u64,
    /// Remaining priming work, in dictionary bytes.
    work_left: u64,
    work_cap: u64,
    decoded: HashMap<&'a [u8], Arc<str>>,
}

#[cfg(feature = "icechunk-dictionaries")]
impl std::fmt::Debug for LocationDecoder<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocationDecoder")
            .field("dictionary_id", &self.dictionary_id)
            .field("dictionary_len", &self.dictionary_len)
            .field("work_left", &self.work_left)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "icechunk-dictionaries")]
impl<'a> LocationDecoder<'a> {
    /// `max_manifest_bytes` is the decoded-manifest size limit, which scales the work budget.
    fn new(dictionary: &[u8], max_manifest_bytes: usize) -> Result<Self, Error> {
        use ruzstd::decoding::errors::DictionaryDecodeError;
        let dict = ruzstd::decoding::Dictionary::decode_dict(dictionary).map_err(|e| match e {
            // Without the magic number Zstd would use the bytes as a "raw content" dictionary.
            // Icechunk only ever writes trained dictionaries.
            DictionaryDecodeError::BadMagicNum { .. } => Error::unsupported(
                "Icechunk location dictionary is not a trained Zstd dictionary (raw-content dictionaries are not supported)",
            ),
            other => fb_err(format!("invalid Icechunk location dictionary: {other}")),
        })?;
        let dictionary_id = dict.id;
        let mut decoder = ruzstd::decoding::FrameDecoder::new();
        decoder.set_max_window_size(MAX_LOCATION_WINDOW_BYTES);
        decoder
            .add_dict(dict)
            .map_err(|e| fb_err(format!("invalid Icechunk location dictionary: {e}")))?;
        let work_cap = u64::try_from(max_manifest_bytes)
            .unwrap_or(u64::MAX)
            .saturating_mul(LOCATION_DICTIONARY_WORK_PER_MANIFEST_BYTE);
        Ok(Self {
            decoder,
            dictionary_id,
            dictionary_len: dictionary.len() as u64,
            work_left: work_cap,
            work_cap,
            decoded: HashMap::new(),
        })
    }

    /// Decode one `compressed_location` (borrowed from the manifest buffer) to its location.
    #[cfg(test)]
    fn decode(&mut self, compressed: &'a [u8]) -> Result<Arc<str>, Error> {
        self.decode_tracked(compressed).map(|(loc, _)| loc)
    }

    /// Decode one `compressed_location` (borrowed from the manifest buffer) to its location,
    /// returning `(location, newly_decoded)`.
    fn decode_tracked(&mut self, compressed: &'a [u8]) -> Result<(Arc<str>, bool), Error> {
        if let Some(location) = self.decoded.get(compressed) {
            return Ok((Arc::clone(location), false));
        }
        let mut buf = [0u8; MAX_COMPRESSED_LOCATION_BYTES];
        let len = self.decompress(compressed, &mut buf)?;
        let location = std::str::from_utf8(&buf[..len])
            .map_err(|e| fb_err(format!("compressed chunk location is not valid UTF-8: {e}")))?;
        let location: Arc<str> = Arc::from(location);
        self.decoded.insert(compressed, Arc::clone(&location));
        Ok((location, true))
    }

    /// Decompress every frame of `src` into `out`, returning the number of bytes written.
    /// Like `ZSTD_decompress`, accepts concatenated and skippable frames; fails with
    /// [`ErrorKind::LimitExceeded`] as soon as the output is known not to fit.
    fn decompress(&mut self, mut src: &[u8], out: &mut [u8]) -> Result<usize, Error> {
        use ruzstd::decoding::BlockDecodingStrategy;
        use ruzstd::decoding::errors::{FrameDecoderError, ReadFrameHeaderError};
        let bad = |detail: String| fb_err(format!("invalid compressed chunk location: {detail}"));
        let cap = out.len();
        let too_long = |observed: usize| {
            Error::limit(
                "Icechunk compressed chunk location bytes",
                observed as u64,
                cap as u64,
            )
        };
        let mut written = 0usize;
        while !src.is_empty() {
            // Priming the decoder copies the dictionary: charge it before doing it.
            let cost = self.dictionary_len.max(1);
            if self.work_left < cost {
                return Err(Error::limit(
                    "Icechunk location dictionary decoding work (bytes)",
                    self.work_cap.saturating_add(cost),
                    self.work_cap,
                ));
            }
            self.work_left -= cost;
            // Frame_Header_Descriptor (meaningless for a skippable frame, which `reset` reports).
            // Bits 0-1: whether the frame names its dictionary. Zstd uses the loaded dictionary
            // either way (and refuses a frame naming another one).
            let descriptor = src.get(4).copied().unwrap_or(0);
            let names_dictionary = descriptor & 0b11 != 0;
            // Bit 2: a content checksum follows the last block. Bits 6-7 / bit 5: the header
            // declares the content size (`Frame_Content_Size_flag` or `Single_Segment_flag`).
            let has_checksum = descriptor & 0b100 != 0;
            let declares_size = descriptor >> 6 != 0 || descriptor & 0b10_0000 != 0;
            let frame_start = written;
            match self.decoder.reset(&mut src) {
                Ok(()) => {}
                Err(FrameDecoderError::ReadFrameHeaderError(ReadFrameHeaderError::SkipFrame {
                    length,
                    ..
                })) => {
                    src = src
                        .get(length as usize..)
                        .ok_or_else(|| bad("truncated skippable frame".into()))?;
                    continue;
                }
                Err(e) => return Err(bad(e.to_string())),
            }
            if !names_dictionary {
                self.decoder
                    .force_dict(self.dictionary_id)
                    .map_err(|e| bad(e.to_string()))?;
            }
            loop {
                // One block at a time: a block decodes to at most 128 KiB, and anything beyond
                // the (capped) window shows up in `can_collect` before the frame ends.
                let finished = self
                    .decoder
                    .decode_blocks(&mut src, BlockDecodingStrategy::UptoBlocks(1))
                    .map_err(|e| bad(e.to_string()))?;
                let pending = self.decoder.can_collect();
                if pending > cap - written {
                    return Err(too_long(written.saturating_add(pending)));
                }
                if finished {
                    break;
                }
            }
            while self.decoder.can_collect() > 0 {
                let n = self
                    .decoder
                    .read(&mut out[written..])
                    .map_err(|e| bad(e.to_string()))?;
                if n == 0 {
                    return Err(too_long(written.saturating_add(self.decoder.can_collect())));
                }
                written += n;
            }
            // `ruzstd` reads the declared content size and the checksum but verifies neither;
            // libzstd (and so Icechunk) refuses a frame that contradicts either one.
            let frame_len = (written - frame_start) as u64;
            let declared = self.decoder.content_size();
            if declares_size && declared != frame_len {
                return Err(bad(format!(
                    "frame declares {declared} content bytes but decodes to {frame_len}"
                )));
            }
            // The checksum is the low 32 bits of the xxHash64 of the frame's content, which the
            // decoder has hashed in full now that everything is collected.
            if has_checksum
                && (self.decoder.get_checksum_from_data().is_none()
                    || self.decoder.get_checksum_from_data()
                        != self.decoder.get_calculated_checksum())
            {
                return Err(bad("content checksum mismatch".into()));
            }
        }
        Ok(written)
    }
}

#[derive(Debug)]
struct ParsedManifest {
    manifest_id: String,
    chunks: NodeChunkMap,
    retained_bytes: usize,
}

#[cfg(test)]
fn parse_manifest_bytes(raw: &[u8], max_bytes: usize) -> Result<ParsedManifest, Error> {
    let limits = ReadLimits::default().with_max_manifest_bytes(max_bytes);
    parse_manifest_bytes_with_limits(raw, &limits, limits.max_parsed_metadata_bytes())
}

fn parse_manifest_bytes_with_limits(
    raw: &[u8],
    limits: &ReadLimits,
    max_parsed_bytes: Option<usize>,
) -> Result<ParsedManifest, Error> {
    let max_bytes = limits.max_manifest_bytes();
    let (_, mut decoded_vec) = unwrap_icechunk_file(raw, FILE_TYPE_MANIFEST, max_bytes)?;
    decoded_vec.shrink_to_fit();
    let decoded_backing_bytes = decoded_vec.capacity();
    // Inline payloads are zero-copy slices of this one buffer, so many `ChunkRef`s aliasing the
    // same inline vector cannot multiply memory (the buffer is already capped by `max_bytes`).
    // We charge `decoded_backing_bytes` once on the first inline chunk so retaining a tiny slice
    // never hides the full backing buffer from memory accounting.
    let decoded = Bytes::from(decoded_vec);
    let root = FbTable::root(&decoded)?;
    let id_bytes = root
        .get_bytes_inline::<12>(0)?
        .ok_or_else(|| fb_err("Manifest missing id"))?;
    let manifest_id = encode_crockford(&id_bytes);

    let mut budget = ParsedBudget::new("parsed Icechunk metadata bytes", max_parsed_bytes);
    budget.try_charge(std::mem::size_of::<NodeChunkMap>())?;
    let mut inline_backing_charged = false;
    let mut total_chunk_refs = 0usize;

    let arr_tabs = root
        .get_table_vec_opt(1)?
        .ok_or_else(|| fb_err("Manifest missing arrays"))?;
    let mut out_charged_cap = arr_tabs.len();
    budget.try_charge_opt(hashmap_table_bytes::<
        [u8; 8],
        HashMap<Box<[u32]>, DecodedChunkRef>,
    >(out_charged_cap))?;
    let mut out: NodeChunkMap = HashMap::with_capacity(arr_tabs.len());
    if out.capacity() > out_charged_cap {
        budget.try_charge_opt(hashmap_table_bytes::<
            [u8; 8],
            HashMap<Box<[u32]>, DecodedChunkRef>,
        >(out.capacity() - out_charged_cap))?;
        out_charged_cap = out.capacity();
    }

    let mut native_intern: HashMap<[u8; 12], Arc<str>> = HashMap::new();
    let mut virtual_intern: HashMap<&str, Arc<str>> = HashMap::new();
    // Decode encoded file paths once per distinct URI. Keep failures lazy: an
    // unrelated invalid target must not prevent reading a different chunk.
    let mut file_locations: HashMap<Arc<str>, Result<Arc<str>, Arc<Error>>> = HashMap::new();
    let mut etag_intern: HashMap<&str, Arc<str>> = HashMap::new();
    // Spec v2: built on the first `compressed_location`, so manifests without any (every
    // spec-v1 manifest, and v2 manifests below Icechunk's compression threshold) pay nothing.
    #[cfg(feature = "icechunk-dictionaries")]
    let mut location_decoder: Option<LocationDecoder<'_>> = None;

    for arr_tab in arr_tabs {
        let arr_tab = arr_tab?;
        let node_id = arr_tab
            .get_bytes_inline::<8>(0)?
            .ok_or_else(|| fb_err("ArrayManifest missing node_id"))?;
        if out.contains_key(&node_id) {
            return Err(fb_err(format!(
                "Manifest contains duplicate ArrayManifest for node_id {}",
                encode_crockford(&node_id)
            )));
        }
        let cref_tabs = arr_tab
            .get_table_vec_opt(1)?
            .ok_or_else(|| fb_err("ArrayManifest missing refs"))?;
        total_chunk_refs = total_chunk_refs
            .checked_add(cref_tabs.len())
            .ok_or_else(|| {
                Error::limit(
                    "Icechunk manifest chunk refs",
                    u64::MAX,
                    u64::try_from(limits.max_manifest_chunk_refs().unwrap_or(usize::MAX))
                        .unwrap_or(u64::MAX),
                )
            })?;
        if let Some(cap) = limits.max_manifest_chunk_refs()
            && total_chunk_refs > cap
        {
            return Err(Error::limit(
                "Icechunk manifest chunk refs",
                u64::try_from(total_chunk_refs).unwrap_or(u64::MAX),
                u64::try_from(cap).unwrap_or(u64::MAX),
            ));
        }

        let mut chunks_charged_cap = cref_tabs.len();
        budget.try_charge_opt(hashmap_table_bytes::<Box<[u32]>, DecodedChunkRef>(
            chunks_charged_cap,
        ))?;
        let mut chunks: HashMap<Box<[u32]>, DecodedChunkRef> =
            HashMap::with_capacity(cref_tabs.len());
        if chunks.capacity() > chunks_charged_cap {
            budget.try_charge_opt(hashmap_table_bytes::<Box<[u32]>, DecodedChunkRef>(
                chunks.capacity() - chunks_charged_cap,
            ))?;
            chunks_charged_cap = chunks.capacity();
        }

        for cref in cref_tabs {
            let cref = cref?;
            let coords_raw = cref
                .get_u32_vec_bytes(0)?
                .ok_or_else(|| fb_err("ChunkRef missing index"))?;
            budget.try_charge(coords_raw.len())?;
            let coords: Box<[u32]> = coords_raw
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect();
            let inline = cref.get_bytes_vec(1)?;
            let native = cref.get_bytes_inline::<12>(4)?;
            let virtual_loc = cref.get_str(5)?;
            let compressed_loc = cref.get_bytes_vec(8)?;
            let payload_count = usize::from(inline.is_some())
                + usize::from(native.is_some())
                + usize::from(virtual_loc.is_some())
                + usize::from(compressed_loc.is_some());
            if payload_count == 0 {
                return Err(fb_err(format!("ChunkRef at {coords:?} has no payload")));
            }
            if payload_count > 1 {
                return Err(fb_err(format!(
                    "ChunkRef at {coords:?} specifies multiple conflicting payloads"
                )));
            }
            let payload = if let Some(inline) = inline {
                if inline.is_empty() {
                    DecodedChunkRef::Inline(Bytes::new())
                } else {
                    if !inline_backing_charged {
                        budget.try_charge(decoded_backing_bytes)?;
                        inline_backing_charged = true;
                    }
                    DecodedChunkRef::Inline(decoded.slice_ref(inline))
                }
            } else if let Some(cid) = native {
                let key = match native_intern.get(&cid) {
                    Some(k) => Arc::clone(k),
                    None => {
                        let key_str = format!("chunks/{}", encode_crockford(&cid));
                        budget.try_charge_opt(arc_str_bytes(&key_str))?;
                        let k: Arc<str> = Arc::from(key_str);
                        native_intern.insert(cid, Arc::clone(&k));
                        k
                    }
                };
                DecodedChunkRef::Native {
                    key,
                    offset: cref.get_u64(2, 0)?,
                    length: cref.get_u64(3, 0)?,
                }
            } else {
                let (location, newly_interned) = if let Some(loc) = virtual_loc {
                    match virtual_intern.get(loc) {
                        Some(u) => (Arc::clone(u), false),
                        None => {
                            if !needs_file_decoding(loc) {
                                budget.try_charge_opt(arc_str_bytes(loc))?;
                            }
                            let u: Arc<str> = Arc::from(loc);
                            virtual_intern.insert(loc, Arc::clone(&u));
                            (u, true)
                        }
                    }
                } else {
                    // The payload count above leaves only a compressed location.
                    #[cfg(not(feature = "icechunk-dictionaries"))]
                    {
                        location_dictionary(&root)?;
                        return Err(Error::unsupported(
                            "Icechunk compressed chunk locations require the icechunk-dictionaries feature",
                        ));
                    }
                    #[cfg(feature = "icechunk-dictionaries")]
                    {
                        let compressed =
                            compressed_loc.ok_or_else(|| fb_err("missing compressed location"))?;
                        let decoder = match &mut location_decoder {
                            Some(d) => d,
                            None => location_decoder.insert(LocationDecoder::new(
                                location_dictionary(&root)?,
                                max_bytes,
                            )?),
                        };
                        let (loc, is_new) = decoder.decode_tracked(compressed)?;
                        if is_new && !needs_file_decoding(&loc) {
                            budget.try_charge_opt(arc_str_bytes(&loc))?;
                        }
                        (loc, is_new)
                    }
                };
                let _ = newly_interned;
                let location = if needs_file_decoding(&location) {
                    if let Some(existing) = file_locations.get(&location) {
                        existing.clone()
                    } else {
                        let decoded_loc = decode_file_location(&location)
                            .map(|cow| match cow {
                                Cow::Borrowed(_) => Arc::clone(&location),
                                Cow::Owned(s) => Arc::<str>::from(s),
                            })
                            .map_err(Arc::new);
                        // Charge only the final retained string or error once per distinct
                        // percent-encoded file location (the raw string is dropped after parse).
                        match &decoded_loc {
                            Ok(u) => {
                                budget.try_charge_opt(arc_str_bytes(u))?;
                            }
                            Err(e) => {
                                let err_bytes = std::mem::size_of::<Error>()
                                    .checked_add(e.message().len())
                                    .and_then(|n| n.checked_add(e.key().map_or(0, str::len)));
                                budget.try_charge_opt(err_bytes)?;
                            }
                        }
                        file_locations.insert(location, decoded_loc.clone());
                        decoded_loc
                    }
                } else {
                    Ok(location)
                };
                let etag = cref.get_str(6)?;
                let last_mod = cref.get_u32_opt(7)?.filter(|&ts| ts != 0);
                let checksum = match (etag, last_mod) {
                    (Some(_), Some(_)) => {
                        return Err(fb_err(format!(
                            "ChunkRef at {coords:?} specifies both checksum_etag and checksum_last_modified"
                        )));
                    }
                    (Some(e), None) => {
                        let etag = match etag_intern.get(e) {
                            Some(t) => Arc::clone(t),
                            None => {
                                budget.try_charge_opt(arc_str_bytes(e))?;
                                let t: Arc<str> = Arc::from(e);
                                etag_intern.insert(e, Arc::clone(&t));
                                t
                            }
                        };
                        Some(ChunkValidator::Etag(etag))
                    }
                    (None, Some(ts)) => Some(ChunkValidator::LastModified(u64::from(ts))),
                    (None, None) => None,
                };
                DecodedChunkRef::Virtual {
                    location,
                    offset: cref.get_u64(2, 0)?,
                    length: cref.get_u64(3, 0)?,
                    checksum,
                }
            };
            if chunks.insert(coords, payload).is_some() {
                return Err(fb_err(
                    "duplicate ChunkRef coordinates in Icechunk ArrayManifest",
                ));
            }
            if chunks.capacity() > chunks_charged_cap {
                budget.try_charge_opt(hashmap_table_bytes::<Box<[u32]>, DecodedChunkRef>(
                    chunks.capacity() - chunks_charged_cap,
                ))?;
                chunks_charged_cap = chunks.capacity();
            }
        }
        out.insert(node_id, chunks);
        if out.capacity() > out_charged_cap {
            budget.try_charge_opt(hashmap_table_bytes::<
                [u8; 8],
                HashMap<Box<[u32]>, DecodedChunkRef>,
            >(out.capacity() - out_charged_cap))?;
            out_charged_cap = out.capacity();
        }
    }
    Ok(ParsedManifest {
        manifest_id,
        chunks: out,
        retained_bytes: budget.used(),
    })
}

/// Validate the manifest's declared compression before decoding its first compressed location.
fn location_dictionary<'a>(root: &FbTable<'a>) -> Result<&'a [u8], Error> {
    // Slot 3 `compression_algorithm` (schema default 1), slot 2 `location_dictionary`.
    match root.get_u8(3, LOCATION_COMPRESSION_ZSTD_DICT)? {
        LOCATION_COMPRESSION_ZSTD_DICT => {}
        LOCATION_COMPRESSION_NONE => {
            return Err(fb_err(
                "Manifest has compressed chunk locations but declares no location compression",
            ));
        }
        other => {
            return Err(Error::unsupported(format!(
                "Icechunk location compression algorithm {other} (supported: 1 = Zstd dictionary)"
            )));
        }
    }
    let dictionary = root.get_bytes_vec(2)?.ok_or_else(|| {
        fb_err("Manifest has compressed chunk locations but no location dictionary")
    })?;
    if dictionary.len() > MAX_LOCATION_DICTIONARY_BYTES {
        return Err(Error::limit(
            "Icechunk location dictionary bytes",
            dictionary.len() as u64,
            MAX_LOCATION_DICTIONARY_BYTES as u64,
        ));
    }
    if dictionary.is_empty() {
        return Err(fb_err("empty Icechunk location dictionary"));
    }
    Ok(dictionary)
}

fn parse_repo_info_ref(
    raw: &[u8],
    ref_spec: &IcechunkRef,
    max_bytes: usize,
) -> Result<Option<SnapshotId>, Error> {
    let (_, decoded) = unwrap_icechunk_file(raw, FILE_TYPE_REPO, max_bytes)?;
    let root = FbTable::root(&decoded)?;
    let snap_tabs = root
        .get_table_vec_opt(4)?
        .ok_or_else(|| fb_err("Repo missing snapshots"))?;
    // Keep validating every table header, including those after the first match.
    let mut index = None;
    let target = match ref_spec {
        IcechunkRef::Branch(name) => Some((2, name)),
        IcechunkRef::Tag(name) => Some((1, name)),
        IcechunkRef::Snapshot(_) => None,
    };
    if let Some((slot, name)) = target {
        for r in root.get_table_vec(slot)? {
            let r = r?;
            if index.is_some() {
                continue;
            }
            let ref_name = r
                .get_str(0)?
                .ok_or_else(|| fb_err("Repo Ref missing name"))?;
            if ref_name == name.as_str() {
                // FlatBuffers omits scalar fields equal to their schema default (0).
                index = Some(r.get_u32(1, 0)? as usize);
            }
        }
    }
    let mut selected = None;
    for (i, snapshot) in snap_tabs.enumerate() {
        let snapshot = snapshot?;
        if index == Some(i) {
            selected = Some(snapshot);
        }
    }
    if let IcechunkRef::Snapshot(id) = ref_spec {
        return Ok(Some(id.clone()));
    }
    if index.is_none() {
        return Ok(None);
    }
    let snapshot = selected.ok_or_else(|| fb_err("Repo Ref snapshot_index out of bounds"))?;
    let id_bytes = snapshot
        .get_bytes_inline::<12>(0)?
        .ok_or_else(|| fb_err("Repo SnapshotInfo missing id"))?;
    Ok(Some(SnapshotId::from_bytes(id_bytes)))
}

fn parse_ref_json_snapshot(bytes: &[u8], key: &str) -> Result<SnapshotId, Error> {
    let val: Value = serde_json::from_slice(bytes).map_err(|e| Error::from(e).with_key(key))?;
    let snap = val.get("snapshot").and_then(Value::as_str).ok_or_else(|| {
        Error::invalid_metadata("Icechunk ref object is missing a \"snapshot\" string")
            .with_key(key)
    })?;
    SnapshotId::new(snap).map_err(|e| {
        Error::invalid_metadata(format!(
            "Icechunk ref object names a bad snapshot id: {}",
            e.message()
        ))
        .with_key(key)
    })
}

// ============================================================================
// Virtual chunk containers
// ============================================================================

/// Virtual-chunk-container declaration from a repository's `config.yaml`.
///
/// Unlike [`UrlPrefix`](crate::UrlPrefix) (which is strictly for remote allowlists), Icechunk
/// container prefixes in `config.yaml` may also name `file:///` or local roots, so they are
/// stored as validated non-empty control-free strings and matched via [`uri_prefix_matches`].
#[derive(Clone, Debug, PartialEq, Eq)]
enum VccPolicy {
    /// No `config.yaml`, or no `virtual_chunk_containers` key.
    Undeclared,
    /// An explicit allowlist; an empty list denies every virtual target.
    Declared(Vec<String>),
}

impl VccPolicy {
    /// Percent-decode `file://` prefixes with [`decode_file_location`] so they compare against
    /// decoded virtual locations.
    ///
    /// A prefix that cannot be decoded (an escape for a separator or control character, or a
    /// path that is not UTF-8, such as `file:///data/%FF/`) is dropped: kept verbatim it could
    /// still textually match some *decoded* location (`file:///data/%25FF/x` decodes to
    /// `file:///data/%FF/x`). Dropping only narrows the allowlist, and the policy stays
    /// `Declared`, so a list whose every prefix is invalid denies everything (fail closed)
    /// rather than becoming `Undeclared`.
    fn normalized(self) -> Self {
        match self {
            Self::Undeclared => Self::Undeclared,
            Self::Declared(prefixes) => Self::Declared(
                prefixes
                    .iter()
                    .filter_map(|p| decode_file_location(p).ok().map(Cow::into_owned))
                    .collect(),
            ),
        }
    }
}

fn needs_file_decoding(location: &str) -> bool {
    location
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("file://"))
        && location.contains('%')
}

/// Decode an Icechunk virtual chunk location into the form handed to [`Store::get_external`].
///
/// Icechunk parses `file://` locations as URLs when writing (`url::Url`), so a file named
/// `sp ace.bin` is stored as `file:///dir/sp%20ace.bin` and `pct%.bin` as `.../pct%25.bin`;
/// on read it percent-decodes the path once. Kerchunk (fsspec) instead stores literal paths.
/// To give [`Store::get_external`] one contract, the *path* of a `file://` location
/// (case-insensitive scheme) is percent-decoded exactly once here:
///
/// - each valid `%XX` escape becomes its byte; a `%` not followed by two hex digits is kept
///   literally (as Icechunk does, so `p%q.bin` stays `p%q.bin`); the result is never decoded
///   again, so `%2520` becomes the literal text `%20`;
/// - escapes that would decode to a path separator (`%2F`, `%5C`), NUL or another control
///   character are refused with [`ErrorKind::Forbidden`]; a path that does not decode to
///   UTF-8 is [`ErrorKind::InvalidMetadata`];
/// - the authority (`localhost` or empty) is left untouched.
///
/// Every other scheme (`s3://`, `gs://`, `http(s)://`, ...) is returned verbatim: those are
/// object keys / URLs whose encoding is the adapter's concern. Traversal (`..` segments after
/// decoding) is refused later by the [`EndpointPolicy`], which inspects the decoded form.
fn decode_file_location(location: &str) -> Result<Cow<'_, str>, Error> {
    if !needs_file_decoding(location) {
        return Ok(Cow::Borrowed(location));
    }
    let path_start = location[7..].find('/').map_or(location.len(), |i| i + 7);
    let (head, path) = location.split_at(path_start);
    let hex = |b: u8| (b as char).to_digit(16);
    let b = path.as_bytes();
    let mut out = Vec::with_capacity(location.len());
    out.extend_from_slice(head.as_bytes());
    let mut decoded_any = false;
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && let Some((h, l)) = b.get(i + 1).zip(b.get(i + 2))
            && let (Some(h), Some(l)) = (hex(*h), hex(*l))
        {
            let byte = ((h << 4) | l) as u8;
            if matches!(byte, b'/' | b'\\') || byte <= 0x1f || byte == 0x7f {
                return Err(Error::forbidden(
                    location,
                    "virtual chunk location refused: percent-encoded path separator or control character",
                ));
            }
            out.push(byte);
            decoded_any = true;
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    if !decoded_any {
        return Ok(Cow::Borrowed(location));
    }
    String::from_utf8(out).map(Cow::Owned).map_err(|_| {
        Error::invalid_metadata(format!(
            "virtual chunk location {location:?} does not percent-decode to UTF-8"
        ))
    })
}

/// How an Icechunk store treats virtual chunks when the repository declares no
/// `virtual_chunk_containers`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum UndeclaredContainers {
    /// Refuse every virtual chunk (the default): a repository must declare where its virtual
    /// chunks may live.
    #[default]
    Deny,
    /// Apply only the [`EndpointPolicy`].
    EndpointPolicyOnly,
}

/// Strip a trailing ` # comment` from an unquoted YAML scalar.
fn strip_yaml_comment(s: &str) -> &str {
    match s.find(" #") {
        Some(at) => &s[..at],
        None => s,
    }
}

/// Parse a (possibly quoted) YAML scalar, refusing shapes this scanner does not understand.
fn yaml_scalar(raw: &str) -> Result<String, Error> {
    let raw = raw.trim();
    let unreadable = || {
        Error::unsupported(format!(
            "cannot read virtual_chunk_containers value {raw:?} in config.yaml"
        ))
    };
    if let Some(q) = raw.chars().next().filter(|c| *c == '"' || *c == '\'') {
        let body = &raw[1..];
        let end = body.find(q).ok_or_else(unreadable)?;
        let rest = body[end + 1..].trim();
        if !(rest.is_empty() || rest.starts_with('#')) || body[..end].contains('\\') {
            return Err(unreadable());
        }
        return Ok(body[..end].to_string());
    }
    let value = strip_yaml_comment(raw).trim();
    if value.starts_with(['[', '{', '&', '*', '!', '|', '>']) {
        return Err(unreadable());
    }
    Ok(value.to_string())
}

fn validate_vcc_prefix(value: &str, source: &str) -> Result<(), Error> {
    if value.trim().is_empty() || value.bytes().any(|b| b <= 0x1f || b == 0x7f) {
        return Err(Error::invalid_metadata(format!(
            "{source}: invalid URL prefix {value:?}: must be non-empty without control characters"
        )));
    }
    Ok(())
}

/// Extract `url_prefix` (or `prefix`) from one FlexBuffers virtual chunk container map.
///
/// Repeated prefix keys are ambiguous (different readers could pick different values), so they
/// are rejected rather than resolved first-wins.
fn flex_container_prefix<'a>(
    container: FlexRef<'a>,
    fallback_key: Option<&str>,
    scan: &mut FlexKeyScan<'a>,
) -> Result<String, Error> {
    let fields = container.map_entries(scan)?.ok_or_else(|| {
        Error::invalid_metadata("repo config virtual_chunk_containers entry must be a map")
    })?;
    let mut found: Option<(&str, FlexRef<'a>)> = None;
    for (k, v) in fields {
        if matches!(k, "url_prefix" | "prefix") {
            if let Some((prev, _)) = found {
                return Err(Error::invalid_metadata(format!(
                    "repo config virtual chunk container declares {prev:?} and {k:?}; expected exactly one url_prefix"
                )));
            }
            found = Some((k, v));
        }
    }
    if let Some((_, v)) = found {
        let s = v.as_str()?.ok_or_else(|| {
            Error::invalid_metadata(
                "repo config virtual chunk container url_prefix must be a string",
            )
        })?;
        validate_vcc_prefix(s, "repo")?;
        return Ok(s.to_string());
    }
    if let Some(key) = fallback_key {
        validate_vcc_prefix(key, "repo")?;
        return Ok(key.to_string());
    }
    Err(Error::invalid_metadata(
        "repo config virtual chunk container entry missing url_prefix",
    ))
}

/// Extract `virtual_chunk_containers` from an Icechunk v2 `Repo` FlatBuffer's embedded FlexBuffers
/// `config` payload (slot 9).
fn parse_vcc_from_flexbuffer(fb: &[u8]) -> Result<VccPolicy, Error> {
    if fb.is_empty() {
        return Ok(VccPolicy::Undeclared);
    }
    // One key-scan budget for the whole payload, so aliased maps cannot multiply the work.
    let mut scan = FlexKeyScan::new(fb);
    let root = FlexRef::root(fb)?;
    let entries = root
        .map_entries(&mut scan)?
        .ok_or_else(|| Error::invalid_metadata("repo config FlexBuffers root must be a map"))?;
    let mut vcc = entries
        .into_iter()
        .filter(|(k, _)| *k == "virtual_chunk_containers")
        .map(|(_, v)| v);
    let Some(vcc_val) = vcc.next() else {
        return Ok(VccPolicy::Undeclared);
    };
    if vcc.next().is_some() {
        return Err(Error::invalid_metadata(
            "repo config declares virtual_chunk_containers more than once",
        ));
    }
    if vcc_val.is_null() {
        return Ok(VccPolicy::Declared(Vec::new()));
    }
    if let Some(map) = vcc_val.map_entries(&mut scan)? {
        let mut prefixes = Vec::with_capacity(map.len());
        for (map_key, container) in map {
            prefixes.push(flex_container_prefix(container, Some(map_key), &mut scan)?);
        }
        return Ok(VccPolicy::Declared(prefixes));
    }
    if let Some(vec) = vcc_val.vec_entries()? {
        let mut prefixes = Vec::with_capacity(vec.len());
        for container in vec {
            prefixes.push(flex_container_prefix(container, None, &mut scan)?);
        }
        return Ok(VccPolicy::Declared(prefixes));
    }
    Err(Error::invalid_metadata(
        "repo config virtual_chunk_containers must be null, a map, or a vector",
    ))
}

/// Read `virtual_chunk_containers` from an Icechunk v2 `repo` object's embedded `config` field.
fn parse_repo_info_vcc(raw: &[u8], max_bytes: usize) -> Result<VccPolicy, Error> {
    let (_, decoded) = unwrap_icechunk_file(raw, FILE_TYPE_REPO, max_bytes)?;
    let root = FbTable::root(&decoded)?;
    match root.get_bytes_vec(9)? {
        Some(fb) => parse_vcc_from_flexbuffer(fb),
        None => Ok(VccPolicy::Undeclared),
    }
}

/// Read `url_prefix` entries under `virtual_chunk_containers` from `config.yaml`.
///
/// This is a line scanner, not a YAML parser, so it fails closed: flow-style collections and
/// other shapes it cannot read are errors rather than silently empty allowlists.
fn parse_vcc_policy(text: &str) -> Result<VccPolicy, Error> {
    let mut prefixes = Vec::new();
    let mut declared = false;
    let mut in_vcc = false;
    let mut vcc_indent = 0usize;
    // Indentation of container entries (direct children of `virtual_chunk_containers:`).
    let mut entry_indent: Option<usize> = None;
    // Column of the current entry's own fields; only `url_prefix`/`prefix` there count.
    let mut field_col: Option<usize> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        if let Some(rest) = trimmed.strip_prefix("virtual_chunk_containers:") {
            if declared {
                return Err(Error::invalid_metadata(
                    "config.yaml declares virtual_chunk_containers more than once",
                ));
            }
            declared = true;
            vcc_indent = indent;
            entry_indent = None;
            field_col = None;
            let value: String = strip_yaml_comment(rest)
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
            match value.as_str() {
                "" => in_vcc = true,
                "[]" | "{}" | "~" | "null" => in_vcc = false,
                _ => {
                    return Err(Error::unsupported(
                        "flow-style virtual_chunk_containers in config.yaml cannot be read; use block style",
                    ));
                }
            }
            continue;
        }
        if !in_vcc {
            continue;
        }
        if indent <= vcc_indent && !trimmed.starts_with('-') {
            in_vcc = false;
            continue;
        }
        let after_dash = trimmed.trim_start_matches('-').trim_start();
        if after_dash.starts_with(['{', '[']) {
            return Err(Error::unsupported(
                "flow-style virtual chunk container entries in config.yaml cannot be read",
            ));
        }
        // Column where the text after any leading `- ` markers starts.
        let content_col = indent + (trimmed.len() - after_dash.len());
        let entry = *entry_indent.get_or_insert(indent);
        let candidate = if indent < entry {
            return Err(Error::unsupported(
                "inconsistent indentation under virtual_chunk_containers in config.yaml",
            ));
        } else if indent == entry {
            // A new container entry. Sequence form (`- url_prefix: ...`) may carry its first
            // field on the same line; mapping form (`name:`) opens a nested block.
            field_col = if trimmed.starts_with('-') && !after_dash.is_empty() {
                Some(content_col)
            } else {
                None
            };
            trimmed.starts_with('-')
        } else {
            // A line inside the current entry. The first one fixes the entry's field column;
            // anything deeper (e.g. `store.s3.prefix`) belongs to a nested sub-block.
            let col = *field_col.get_or_insert(content_col);
            !trimmed.starts_with('-') && indent == col
        };
        if !candidate {
            continue;
        }
        if let Some(val) = after_dash
            .strip_prefix("url_prefix:")
            .or_else(|| after_dash.strip_prefix("prefix:"))
        {
            let value = yaml_scalar(val)?;
            validate_vcc_prefix(&value, "config.yaml")?;
            prefixes.push(value);
        }
    }
    Ok(if declared {
        VccPolicy::Declared(prefixes)
    } else {
        VccPolicy::Undeclared
    })
}

// ============================================================================
// Opening
// ============================================================================

/// Read `key` refusing anything over `cap` bytes, whether or not the store honours `max_bytes`.
async fn get_bounded<S: Store + ?Sized>(
    store: &S,
    key: &str,
    cap: usize,
) -> Result<Option<Bytes>, Error> {
    let opts = GetOptions::default().with_max_bytes(u64::try_from(cap).unwrap_or(u64::MAX));
    match store.get(key, opts).await.map_err(|e| e.or_key(key))? {
        Some(res) if res.bytes.len() > cap => {
            Err(Error::limit("object bytes", res.bytes.len() as u64, cap as u64).with_key(key))
        }
        other => Ok(other.map(|r| r.bytes)),
    }
}

/// Where [`IcechunkBuilder`] gets the repository's `config.yaml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConfigYaml<'a> {
    /// Read `config.yaml` from the repository (the default).
    Fetch,
    /// Use these bytes (for example ones you already fetched and fingerprinted).
    Bytes(&'a [u8]),
    /// The repository has no `config.yaml`.
    Absent,
}

#[derive(Debug, Clone)]
enum ConfigSource {
    Fetch,
    Bytes(Vec<u8>),
    Absent,
}

#[derive(Debug)]
enum RepoProbe {
    /// `repo` was fetched and exists (authoritative Icechunk v2 repository).
    V2(Bytes),
    /// `repo` was probed and does not exist (legacy Icechunk v1 repository).
    V1,
    /// `repo` has not been probed yet (e.g. `IcechunkRef::Snapshot` resolved directly).
    Unprobed,
}

/// Configures and opens an [`IcechunkStore`]; see [`IcechunkStore::builder`].
pub struct IcechunkBuilder<S> {
    backing: S,
    version: IcechunkRef,
    config_yaml: ConfigSource,
    undeclared: UndeclaredContainers,
    policy: EndpointPolicy,
    limits: ReadLimits,
}

impl<S> fmt::Debug for IcechunkBuilder<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IcechunkBuilder")
            .field("version", &self.version)
            .field("config_yaml", &self.config_yaml)
            .field("undeclared", &self.undeclared)
            .field("policy", &self.policy)
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl<S: Store> IcechunkBuilder<S> {
    /// Which version to open (default: [`IcechunkRef::main`]).
    #[must_use]
    pub fn version(mut self, version: IcechunkRef) -> Self {
        self.version = version;
        self
    }

    /// Where to get `config.yaml` (default: [`ConfigYaml::Fetch`]).
    #[must_use]
    pub fn config_yaml(mut self, config: ConfigYaml<'_>) -> Self {
        self.config_yaml = match config {
            ConfigYaml::Fetch => ConfigSource::Fetch,
            ConfigYaml::Bytes(b) => ConfigSource::Bytes(b.to_vec()),
            ConfigYaml::Absent => ConfigSource::Absent,
        };
        self
    }

    /// What to do with virtual chunks when the repository declares no containers (default:
    /// [`UndeclaredContainers::Deny`]).
    #[must_use]
    pub fn undeclared_containers(mut self, undeclared: UndeclaredContainers) -> Self {
        self.undeclared = undeclared;
        self
    }

    /// The policy every virtual chunk target must pass, in addition to the repository's
    /// declared containers (default: [`EndpointPolicy::default`]).
    #[must_use]
    pub fn endpoints(mut self, policy: EndpointPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Size limits for repository objects and reads.
    #[must_use]
    pub fn limits(mut self, limits: ReadLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Resolve the version, read `config.yaml` and the snapshot, and open the store.
    pub async fn open(self) -> Result<IcechunkStore<S>, Error> {
        let Self {
            backing,
            version,
            config_yaml,
            undeclared,
            policy,
            limits,
        } = self;
        let (snapshot_id, repo_probe) =
            IcechunkStore::resolve_with_repo(&backing, &version, &limits).await?;
        let max = limits.max_manifest_bytes();
        let vcc = match config_yaml {
            ConfigSource::Fetch => {
                // Probe v2 `repo` first. When a v2 `repo` object exists, its embedded
                // RepositoryConfig (slot 9) is authoritative over any retained legacy v1
                // `config.yaml` (never fall back to `config.yaml` in a v2 repository).
                let v2_repo = match repo_probe {
                    RepoProbe::V2(raw) => Some(raw),
                    RepoProbe::V1 => None,
                    RepoProbe::Unprobed => {
                        get_bounded(&backing, "repo", max_raw_object_bytes(max)).await?
                    }
                };
                if let Some(raw) = v2_repo {
                    parse_repo_info_vcc(&raw, max).map_err(|e| e.or_key("repo"))?
                } else if let Some(bytes) =
                    get_bounded(&backing, "config.yaml", MAX_CONFIG_YAML_BYTES).await?
                {
                    let text = std::str::from_utf8(&bytes).map_err(|_| {
                        Error::invalid_metadata("config.yaml is not UTF-8").with_key("config.yaml")
                    })?;
                    parse_vcc_policy(text).map_err(|e| e.with_key("config.yaml"))?
                } else {
                    VccPolicy::Undeclared
                }
            }
            ConfigSource::Bytes(bytes) => {
                let text = std::str::from_utf8(&bytes).map_err(|_| {
                    Error::invalid_metadata("config.yaml is not UTF-8").with_key("config.yaml")
                })?;
                parse_vcc_policy(text).map_err(|e| e.with_key("config.yaml"))?
            }
            ConfigSource::Absent => VccPolicy::Undeclared,
        }
        .normalized();

        let vcc_bytes = vcc_retained_bytes(&vcc).ok_or_else(|| {
            Error::limit(
                "parsed Icechunk metadata bytes",
                u64::MAX,
                u64::try_from(limits.max_parsed_metadata_bytes().unwrap_or(usize::MAX))
                    .unwrap_or(u64::MAX),
            )
        })?;
        let snap_key = format!("snapshots/{snapshot_id}");
        let snap_raw = get_bounded(&backing, &snap_key, max_raw_object_bytes(max))
            .await?
            .ok_or_else(|| Error::not_found(&snap_key))?;
        let snapshot = parse_snapshot_bytes_with_limits(&snap_raw, &limits, vcc_bytes)
            .map_err(|e| e.or_key(&snap_key))?;
        if snapshot.snapshot_id != snapshot_id {
            return Err(fb_err(format!(
                "expected snapshot {snapshot_id}, found {}",
                snapshot.snapshot_id
            ))
            .with_key(snap_key));
        }
        let hierarchy = ZarrHierarchy::from_v3_nodes(
            snapshot
                .nodes
                .iter()
                .map(|(path, node)| {
                    let n = match &node.data {
                        NodeData::Group(g) => ZarrNode::Group(g.clone()),
                        NodeData::Array { meta, .. } => ZarrNode::Array((**meta).clone()),
                    };
                    (path.clone(), n)
                })
                .collect(),
        );
        let mut snapshot_retained_bytes = vcc_bytes
            .saturating_add(snapshot_id.as_str().len())
            .saturating_add(hierarchy.retained_bytes());
        for (path, node) in &snapshot.nodes {
            let entry = snapshot_node_retained_bytes(path, node).unwrap_or(usize::MAX);
            snapshot_retained_bytes = snapshot_retained_bytes.saturating_add(entry);
        }
        snapshot_retained_bytes = snapshot_retained_bytes.max(snapshot.retained_bytes);
        if let Some(cap) = limits.max_parsed_metadata_bytes()
            && snapshot_retained_bytes > cap
        {
            return Err(Error::limit(
                "parsed Icechunk metadata bytes",
                u64::try_from(snapshot_retained_bytes).unwrap_or(u64::MAX),
                u64::try_from(cap).unwrap_or(u64::MAX),
            )
            .with_key(snap_key));
        }
        let remaining_for_cache = limits
            .max_parsed_metadata_bytes()
            .map(|cap| cap.saturating_sub(snapshot_retained_bytes));
        let cache_byte_cap = match (limits.max_cached_manifest_bytes(), remaining_for_cache) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let manifests = Mutex::new(BoundedFifoCache::new(
            limits.max_cached_manifests(),
            cache_byte_cap,
        ));
        Ok(IcechunkStore {
            backing,
            snapshot_id,
            nodes: snapshot.nodes,
            hierarchy,
            snapshot_retained_bytes,
            vcc,
            undeclared,
            policy,
            limits,
            manifests,
        })
    }
}

/// Bounded FIFO map keyed by manifest id, capped by entry count and optionally by retained bytes.
#[derive(Debug)]
struct BoundedFifoCache<V> {
    map: HashMap<String, (V, usize)>,
    order: VecDeque<String>,
    max_entries: usize,
    max_bytes: Option<usize>,
    retained_bytes: usize,
}

impl<V> BoundedFifoCache<V> {
    fn new(max_entries: usize, max_bytes: Option<usize>) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            max_entries,
            max_bytes,
            retained_bytes: 0,
        }
    }

    fn get(&self, key: &str) -> Option<&V> {
        self.map.get(key).map(|(v, _)| v)
    }

    fn len(&self) -> usize {
        self.map.len()
    }

    fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
        self.retained_bytes = 0;
    }

    fn evict_oldest(&mut self) -> bool {
        let Some(oldest) = self.order.pop_front() else {
            return false;
        };
        if let Some((_, bytes)) = self.map.remove(&oldest) {
            self.retained_bytes = self.retained_bytes.saturating_sub(bytes);
        }
        true
    }

    fn insert_if_absent(&mut self, key: String, value: V, payload_bytes: usize) {
        if self.max_entries == 0 || self.map.contains_key(&key) {
            return;
        }
        let entry_bytes = payload_bytes
            .saturating_add(key.capacity().saturating_mul(2))
            .saturating_add(std::mem::size_of::<(String, (V, usize))>())
            .saturating_add(std::mem::size_of::<String>());
        if let Some(max_bytes) = self.max_bytes {
            if entry_bytes > max_bytes {
                return;
            }
            while self.map.len() >= self.max_entries
                || self.retained_bytes.saturating_add(entry_bytes) > max_bytes
            {
                if !self.evict_oldest() {
                    break;
                }
            }
        } else {
            while self.map.len() >= self.max_entries {
                if !self.evict_oldest() {
                    break;
                }
            }
        }
        self.order.push_back(key.clone());
        self.map.insert(key, (value, entry_bytes));
        self.retained_bytes = self.retained_bytes.saturating_add(entry_bytes);
    }
}

// ============================================================================
// The store
// ============================================================================

struct Query {
    slot: usize,
    coords: CoordsBuf,
    cursor: usize,
    // Exclusive upper bound, tightened on each provisional hit or error.
    end: usize,
}
struct ArrayBatch<'a> {
    node_id: &'a [u8; 8],
    manifests: &'a [ManifestRefEntry],
    queries: Vec<Query>,
}

impl<'a> ArrayBatch<'a> {
    fn new(node_id: &'a [u8; 8], manifests: &'a [ManifestRefEntry]) -> Self {
        Self {
            node_id,
            manifests,
            queries: Vec::new(),
        }
    }

    fn push(&mut self, slot: usize, coords: CoordsBuf) {
        self.queries.push(Query {
            slot,
            coords,
            cursor: 0,
            end: self.manifests.len(),
        });
    }
}

/// A read-only [`Store`] over one pinned snapshot of an Icechunk repository.
///
/// Reading `"<node>/zarr.json"` returns the node's Zarr v3 metadata; reading
/// `"<array>/c/<i>/<j>/…"` resolves the chunk through the snapshot's manifests (inline bytes,
/// native `chunks/<id>` slices, or virtual chunks, which must lie in a container the repository
/// declares and pass the [`EndpointPolicy`]).
///
/// Because opening a snapshot already loads every node's metadata, [`Self::hierarchy`] is
/// synchronous and infallible (unlike `KerchunkStore::open_hierarchy`, which is `async` and
/// fallible).
pub struct IcechunkStore<S> {
    backing: S,
    snapshot_id: SnapshotId,
    nodes: BTreeMap<String, SnapshotNode>,
    hierarchy: ZarrHierarchy,
    snapshot_retained_bytes: usize,
    vcc: VccPolicy,
    undeclared: UndeclaredContainers,
    policy: EndpointPolicy,
    limits: ReadLimits,
    manifests: Mutex<BoundedFifoCache<Arc<NodeChunkMap>>>,
}

impl<S> fmt::Debug for IcechunkStore<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IcechunkStore")
            .field("snapshot_id", &self.snapshot_id)
            .field("vcc", &self.vcc)
            .field("undeclared", &self.undeclared)
            .field("policy", &self.policy)
            .finish_non_exhaustive()
    }
}

impl<S: Store> IcechunkStore<S> {
    /// Start configuring a store over the repository root `backing` (the store holding
    /// `refs/`, `snapshots/`, `manifests/` and `chunks/`). Virtual chunk targets are read
    /// through `backing`'s [`Store::get_external`].
    pub fn builder(backing: S) -> IcechunkBuilder<S> {
        IcechunkBuilder {
            backing,
            version: IcechunkRef::main(),
            config_yaml: ConfigSource::Fetch,
            undeclared: UndeclaredContainers::Deny,
            policy: EndpointPolicy::default(),
            limits: ReadLimits::default(),
        }
    }

    /// Resolve `version` to a snapshot id without opening the snapshot.
    ///
    /// Probes a v2 `repo` object first; when present, it is authoritative for branches and tags
    /// (missing refs return [`ErrorKind::NotFound`] without falling back to legacy v1 files).
    /// When `repo` is absent, falls back to legacy v1 `refs/branch.<name>/ref.json` (or the first
    /// sequence file found with [`Store::list_dir`]) and `refs/tag.<name>/ref.json` (where a
    /// deletion marker makes the tag [`ErrorKind::NotFound`]).
    pub async fn resolve(
        backing: &S,
        version: &IcechunkRef,
        limits: &ReadLimits,
    ) -> Result<SnapshotId, Error> {
        Self::resolve_with_repo(backing, version, limits)
            .await
            .map(|(id, _)| id)
    }

    async fn resolve_with_repo(
        backing: &S,
        version: &IcechunkRef,
        limits: &ReadLimits,
    ) -> Result<(SnapshotId, RepoProbe), Error> {
        if let IcechunkRef::Snapshot(id) = version {
            return Ok((id.clone(), RepoProbe::Unprobed));
        }

        let max = limits.max_manifest_bytes();
        let raw_cap = max_raw_object_bytes(max);
        // Probe authoritative Icechunk v2 `repo` first. If present, never fall back to legacy
        // v1 `refs/` files.
        if let Some(raw) = get_bounded(backing, "repo", raw_cap).await? {
            let id = parse_repo_info_ref(&raw, version, max)
                .map_err(|e| e.or_key("repo"))?
                .ok_or_else(|| {
                    let key = match version {
                        IcechunkRef::Branch(name) => format!("refs/branch.{name}"),
                        IcechunkRef::Tag(name) => format!("refs/tag.{name}"),
                        IcechunkRef::Snapshot(_) => "repo".to_string(),
                    };
                    Error::not_found(key)
                })?;
            return Ok((id, RepoProbe::V2(raw)));
        }

        if let IcechunkRef::Branch(name) | IcechunkRef::Tag(name) = version
            && !name.is_spec_v1_segment()
        {
            return Err(Error::invalid_input(format!(
                "invalid Icechunk ref name {name:?}: names containing `/` or `\\` are only supported in spec-v2 repositories, and this repository has no `repo` object"
            )));
        }
        match version {
            IcechunkRef::Snapshot(id) => Ok((id.clone(), RepoProbe::V1)),
            IcechunkRef::Tag(name) => {
                let deleted = format!("refs/tag.{name}/ref.json.deleted");
                if get_bounded(backing, &deleted, MAX_REF_JSON_BYTES)
                    .await?
                    .is_some()
                {
                    return Err(Error::not_found(format!("refs/tag.{name}")));
                }
                let key = format!("refs/tag.{name}/ref.json");
                let bytes = get_bounded(backing, &key, MAX_REF_JSON_BYTES)
                    .await?
                    .ok_or_else(|| Error::not_found(&key))?;
                Ok((parse_ref_json_snapshot(&bytes, &key)?, RepoProbe::V1))
            }
            IcechunkRef::Branch(name) => {
                let ref_json = format!("refs/branch.{name}/ref.json");
                if let Some(bytes) = get_bounded(backing, &ref_json, MAX_REF_JSON_BYTES).await? {
                    return Ok((parse_ref_json_snapshot(&bytes, &ref_json)?, RepoProbe::V1));
                }
                let dir = format!("refs/branch.{name}");
                let listing = match backing.list_dir(&dir).await {
                    Ok(listing) => listing,
                    Err(e) if e.kind() == ErrorKind::Unsupported => None,
                    Err(e) => return Err(e),
                };
                match listing {
                    Some(mut names) => {
                        names.sort();
                        if let Some(first) = names
                            .into_iter()
                            .find(|k| k.ends_with(".json") && !k.ends_with(".deleted"))
                        {
                            let key = format!("{dir}/{first}");
                            let bytes = get_bounded(backing, &key, MAX_REF_JSON_BYTES)
                                .await?
                                .ok_or_else(|| Error::not_found(&key))?;
                            return Ok((parse_ref_json_snapshot(&bytes, &key)?, RepoProbe::V1));
                        }
                        Err(Error::not_found(dir))
                    }
                    None => Err(Error::unsupported(format!(
                        "cannot resolve Icechunk branch {name:?}: the store cannot list refs/ and the repository has no v2 repo object; open an explicit snapshot or tag instead"
                    ))
                    .with_key(dir)),
                }
            }
        }
    }

    /// The backing store holding the repository.
    pub fn inner(&self) -> &S {
        &self.backing
    }

    /// The pinned snapshot.
    #[inline]
    pub fn snapshot_id(&self) -> &SnapshotId {
        &self.snapshot_id
    }

    /// The Zarr hierarchy (groups and arrays) of the pinned snapshot.
    ///
    /// This is synchronous and infallible because snapshot opening already parsed every node's
    /// metadata (contrast with `KerchunkStore::open_hierarchy`, which is `async` and returns
    /// `Result`).
    #[inline]
    pub fn hierarchy(&self) -> &ZarrHierarchy {
        &self.hierarchy
    }

    /// Estimated metadata bytes retained by the pinned snapshot (nodes, hierarchy, manifest
    /// references, and virtual chunk container configuration), excluding cached manifests.
    #[inline]
    pub fn snapshot_metadata_bytes(&self) -> usize {
        self.snapshot_retained_bytes
    }

    /// Estimated metadata bytes currently retained by parsed manifests in the manifest cache.
    pub fn cached_manifest_bytes(&self) -> usize {
        self.manifests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retained_bytes()
    }

    /// Number of parsed manifests currently retained in the manifest cache.
    pub fn cached_manifest_count(&self) -> usize {
        self.manifests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Total estimated metadata bytes retained by this store (pinned snapshot plus cached
    /// manifests).
    pub fn retained_metadata_bytes(&self) -> usize {
        self.snapshot_retained_bytes
            .saturating_add(self.cached_manifest_bytes())
    }

    /// Drop all parsed manifests from the in-memory manifest cache.
    pub fn clear_manifest_cache(&self) {
        self.manifests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// Resolve chunk-grid coordinates for one array, replacing `out` in caller order.
    /// Holes are `None`. Unknown arrays, rank mismatches and out-of-grid coordinates
    /// return [`ErrorKind::InvalidInput`]. Discard partial output on error.
    ///
    /// Visits manifests in snapshot order, loading each candidate once for all
    /// still-unresolved coordinates. With warm manifests and sufficient output
    /// capacity, successful batches allocate nothing. No chunk data is fetched.
    pub async fn resolve_coords_batch<const N: usize>(
        &self,
        path: &str,
        coords: &[[u64; N]],
        out: &mut Vec<Option<ChunkLocation>>,
    ) -> Result<(), Error> {
        let array = self
            .hierarchy
            .array_ref(path)
            .ok_or_else(|| Error::invalid_input(format!("no array at path {path:?}")))?;
        array.validate_rank(N)?;
        for index in coords {
            array.validate_bounds(index)?;
        }
        let NodeData::Array {
            node_id,
            manifests,
            repeated_ids,
            ..
        } = &self.nodes[array.path()].data
        else {
            unreachable!("hierarchy built from snapshot arrays")
        };
        out.clear();
        out.resize(coords.len(), None);
        let mut remaining = coords.len();
        let mut cold_suffix = None;
        'manifests: for (rank, mref) in manifests.iter().enumerate() {
            if remaining == 0 {
                break;
            }
            let mut loaded = None;
            for (index, slot) in coords.iter().zip(out.iter_mut()) {
                // Icechunk stores u32 coordinates. Wider indices cannot match
                // parse_chunk_suffix either, even if inside the Zarr grid.
                if slot.is_some() || index.iter().any(|&c| c > u32::MAX as u64) {
                    continue;
                }
                let pos = index.map(|c| c as u32);
                if !mref.contains(&pos) {
                    continue;
                }
                let manifest = match &loaded {
                    Some(m) => m,
                    None if *repeated_ids => {
                        let Some(hit) = self.cached_manifest(&mref.manifest_id) else {
                            cold_suffix = Some(&manifests[rank..]);
                            break 'manifests;
                        };
                        loaded.insert(hit)
                    }
                    None => loaded.insert(self.load_manifest(&mref.manifest_id).await?),
                };
                let Some(chunks) = manifest.get(node_id) else {
                    break;
                };
                if let Some(cref) = chunks.get(pos.as_slice()) {
                    *slot = self
                        .finish_resolved(Some(cref.clone()))
                        .map_err(|e| e.or_key(&array.key_unchecked(index)))?;
                    remaining -= 1;
                }
            }
        }
        // For repeated ids the loop above only used warm entries. On the
        // first miss, group the remaining references without re-reading the prefix.
        if let Some(suffix) = cold_suffix {
            let mut batch = ArrayBatch::new(node_id, suffix);
            for (i, pos) in coords.iter().enumerate() {
                if out[i].is_none() && pos.iter().all(|&c| c <= u32::MAX as u64) {
                    batch.push(i, CoordsBuf::Heap(pos.map(|c| c as u32).to_vec()));
                }
            }
            let refs = self.lookup_chunk_refs(vec![batch], coords.len(), 1).await;
            for (i, cref) in refs.into_iter().enumerate() {
                if let Some(cref) = cref? {
                    out[i] = self
                        .finish_resolved(Some(cref))
                        .map_err(|e| e.or_key(&array.key_unchecked(&coords[i])))?;
                }
            }
        }
        Ok(())
    }

    /// `(array path, chunk coordinates)` for a chunk key of an array in this snapshot.
    fn parse_chunk_key(&self, key: &str) -> Option<(&str, &SnapshotNode, CoordsBuf)> {
        let norm = key.trim_matches('/');
        if norm.is_empty() {
            return None;
        }
        for (idx, _) in norm.rmatch_indices('/') {
            let array_path = &norm[..idx];
            if let Some((path, node)) = self.nodes.get_key_value(array_path)
                && let NodeData::Array { meta, .. } = &node.data
                && let Some(coords) =
                    parse_chunk_suffix(&norm[idx + 1..], meta.chunk_key, meta.shape.len())
            {
                return Some((path.as_str(), node, coords));
            }
        }
        if let Some((path, node)) = self.nodes.get_key_value("")
            && let NodeData::Array { meta, .. } = &node.data
            && let Some(coords) = parse_chunk_suffix(norm, meta.chunk_key, meta.shape.len())
        {
            return Some((path.as_str(), node, coords));
        }
        None
    }

    fn array_prefix_for<'a>(&'a self, norm: &'a str) -> Option<(&'a SnapshotNode, &'a str)> {
        if let Some(node) = self.nodes.get(norm)
            && matches!(node.data, NodeData::Array { .. })
        {
            return Some((node, ""));
        }
        for (idx, _) in norm.rmatch_indices('/') {
            let array_path = &norm[..idx];
            if let Some(node) = self.nodes.get(array_path)
                && matches!(node.data, NodeData::Array { .. })
            {
                return Some((node, &norm[idx + 1..]));
            }
        }
        if !norm.is_empty()
            && let Some(node) = self.nodes.get("")
            && matches!(node.data, NodeData::Array { .. })
        {
            return Some((node, norm));
        }
        None
    }

    async fn list_array_chunks(
        &self,
        node: &SnapshotNode,
        rel_subpath: &str,
        names: &mut std::collections::BTreeSet<String>,
    ) -> Result<(), Error> {
        let NodeData::Array {
            meta,
            node_id,
            manifests,
            ..
        } = &node.data
        else {
            return Ok(());
        };
        if manifests.is_empty() {
            return Ok(());
        }
        let ndim = meta.shape.len();
        let encoding = meta.chunk_key;

        // 0-D scalar array: single chunk directly under the array root.
        if ndim == 0 {
            if !rel_subpath.is_empty() {
                return Ok(());
            }
            let leaf = match encoding {
                ChunkKeyEncoding::Default { .. } => "c",
                ChunkKeyEncoding::V2 { .. } => "0",
            };
            for mref in manifests {
                let manifest = self.load_manifest(&mref.manifest_id).await?;
                if manifest.get(node_id).is_some_and(|m| !m.is_empty()) {
                    names.insert(leaf.to_string());
                    break;
                }
            }
            return Ok(());
        }

        match encoding {
            ChunkKeyEncoding::Default { separator: '/' } => {
                if rel_subpath.is_empty() {
                    for mref in manifests {
                        let manifest = self.load_manifest(&mref.manifest_id).await?;
                        if manifest.get(node_id).is_some_and(|m| !m.is_empty()) {
                            names.insert("c".to_string());
                            break;
                        }
                    }
                    return Ok(());
                }
                let tail = if rel_subpath == "c" {
                    ""
                } else if let Some(rest) = rel_subpath.strip_prefix("c/") {
                    rest
                } else {
                    return Ok(());
                };
                let Some(prefix_coords) = parse_coord_prefix(tail) else {
                    return Ok(());
                };
                if prefix_coords.len() >= ndim {
                    return Ok(());
                }
                for mref in manifests {
                    if !mref.may_contain_prefix(&prefix_coords) {
                        continue;
                    }
                    let manifest = self.load_manifest(&mref.manifest_id).await?;
                    if let Some(chunks) = manifest.get(node_id) {
                        for coords in chunks.keys() {
                            if coords.len() == ndim && coords.starts_with(&prefix_coords) {
                                names.insert(coords[prefix_coords.len()].to_string());
                            }
                        }
                    }
                }
            }
            ChunkKeyEncoding::V2 { separator: '/' } => {
                let Some(prefix_coords) = parse_coord_prefix(rel_subpath) else {
                    return Ok(());
                };
                if prefix_coords.len() >= ndim {
                    return Ok(());
                }
                for mref in manifests {
                    if !mref.may_contain_prefix(&prefix_coords) {
                        continue;
                    }
                    let manifest = self.load_manifest(&mref.manifest_id).await?;
                    if let Some(chunks) = manifest.get(node_id) {
                        for coords in chunks.keys() {
                            if coords.len() == ndim && coords.starts_with(&prefix_coords) {
                                names.insert(coords[prefix_coords.len()].to_string());
                            }
                        }
                    }
                }
            }
            ChunkKeyEncoding::Default { .. } | ChunkKeyEncoding::V2 { .. } => {
                if !rel_subpath.is_empty() {
                    return Ok(());
                }
                for mref in manifests {
                    let manifest = self.load_manifest(&mref.manifest_id).await?;
                    if let Some(chunks) = manifest.get(node_id) {
                        for coords in chunks.keys() {
                            if coords.len() == ndim {
                                names.insert(format_chunk_suffix(coords, encoding));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn cached_manifest(&self, manifest_id: &str) -> Option<Arc<NodeChunkMap>> {
        self.manifests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(manifest_id)
            .cloned()
    }

    async fn load_manifest(&self, manifest_id: &str) -> Result<Arc<NodeChunkMap>, Error> {
        if let Some(hit) = self.cached_manifest(manifest_id) {
            return Ok(hit);
        }
        let mkey = format!("manifests/{manifest_id}");
        let max = self.limits.max_manifest_bytes();
        let raw = get_bounded(&self.backing, &mkey, max_raw_object_bytes(max))
            .await?
            .ok_or_else(|| Error::not_found(&mkey))?;
        let parsed = match self.limits.max_parsed_metadata_bytes() {
            None => parse_manifest_bytes_with_limits(&raw, &self.limits, None),
            Some(total_cap) => {
                let remaining_after_snap = total_cap.saturating_sub(self.snapshot_retained_bytes);
                let cached = self.cached_manifest_bytes();
                let headroom = remaining_after_snap.saturating_sub(cached);
                match parse_manifest_bytes_with_limits(&raw, &self.limits, Some(headroom)) {
                    Ok(parsed) => Ok(parsed),
                    Err(e) if e.kind() == ErrorKind::LimitExceeded && cached > 0 => {
                        // Evict cached manifests FIFO to reclaim headroom within
                        // `max_parsed_metadata_bytes` before retrying once.
                        let needed = e
                            .limit_exceeded()
                            .map(|(obs, _)| usize::try_from(obs).unwrap_or(usize::MAX));
                        {
                            let mut cache =
                                self.manifests.lock().unwrap_or_else(|e| e.into_inner());
                            let target_cache = needed
                                .map(|n| remaining_after_snap.saturating_sub(n))
                                .unwrap_or(0);
                            while cache.retained_bytes() > target_cache && cache.evict_oldest() {}
                        }
                        let new_headroom =
                            remaining_after_snap.saturating_sub(self.cached_manifest_bytes());
                        match parse_manifest_bytes_with_limits(
                            &raw,
                            &self.limits,
                            Some(new_headroom),
                        ) {
                            Ok(parsed) => Ok(parsed),
                            Err(e2)
                                if e2.kind() == ErrorKind::LimitExceeded
                                    && self.cached_manifest_bytes() > 0 =>
                            {
                                self.clear_manifest_cache();
                                parse_manifest_bytes_with_limits(
                                    &raw,
                                    &self.limits,
                                    Some(remaining_after_snap),
                                )
                            }
                            other => other,
                        }
                    }
                    other => other,
                }
            }
        }
        .map_err(|e| e.or_key(&mkey))?;
        if parsed.manifest_id != manifest_id {
            return Err(fb_err(format!(
                "expected manifest {manifest_id}, found {}",
                parsed.manifest_id
            ))
            .with_key(mkey));
        }
        let chunks = Arc::new(parsed.chunks);
        self.manifests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert_if_absent(
                manifest_id.to_string(),
                Arc::clone(&chunks),
                parsed.retained_bytes,
            );
        Ok(chunks)
    }

    /// Schedule only the first untried candidate per key. When a manifest arrives,
    /// also probe keys that might reach it later, retaining only their earliest
    /// hit or error. This handles even opposite manifest orders across arrays.
    async fn lookup_chunk_refs(
        &self,
        mut arrays: Vec<ArrayBatch<'_>>,
        len: usize,
        concurrency: usize,
    ) -> Vec<Result<Option<DecodedChunkRef>, Error>> {
        let mut out: Vec<_> = (0..len).map(|_| Ok(None)).collect();
        // Index snapshot references once per participating array, not per key.
        // Removing an id records that it has been probed for the entire batch.
        let mut groups: HashMap<&str, Vec<(usize, usize)>> = HashMap::new();
        for (index, array) in arrays.iter().enumerate() {
            for (rank, mref) in array.manifests.iter().enumerate() {
                groups
                    .entry(&mref.manifest_id)
                    .or_default()
                    .push((index, rank));
            }
        }
        loop {
            let mut pending = Vec::new();
            for array in &mut arrays {
                for query in &mut array.queries {
                    while query.cursor < query.end {
                        let mref = &array.manifests[query.cursor];
                        let id = mref.manifest_id.as_str();
                        if mref.contains(query.coords.as_slice())
                            && let Some(group) = groups.get_mut(id)
                        {
                            // An empty group is already scheduled in this wave.
                            if !group.is_empty() {
                                pending.push((id, std::mem::take(group)));
                            }
                            break;
                        }
                        query.cursor += 1;
                    }
                }
            }
            if pending.is_empty() {
                break;
            }
            // Stream completions so uncached maps drop before polling the next one.
            let mut loads = stream::iter(0..pending.len())
                .map(|j| {
                    let id = pending[j].0;
                    async move { (j, self.load_manifest(id).await) }
                })
                .buffer_unordered(concurrency.max(1));
            while let Some((j, loaded)) = loads.next().await {
                let (id, group) = &pending[j];
                groups.remove(id);
                for &(index, rank) in group {
                    let array = &mut arrays[index];
                    let mref = &array.manifests[rank];
                    for query in &mut array.queries {
                        let coords = query.coords.as_slice();
                        if rank < query.cursor || rank >= query.end || !mref.contains(coords) {
                            continue;
                        }
                        out[query.slot] = match &loaded {
                            Err(e) => Err(e.replay()),
                            Ok(map) => {
                                let Some(cref) = map.get(array.node_id).and_then(|m| m.get(coords))
                                else {
                                    continue;
                                };
                                Ok(Some(cref.clone()))
                            }
                        };
                        query.end = rank;
                    }
                }
            }
        }
        out
    }

    async fn lookup_chunk_ref(&self, key: &str) -> Result<Option<DecodedChunkRef>, Error> {
        let Some((_, node, coords)) = self.parse_chunk_key(key) else {
            return Ok(None);
        };
        let NodeData::Array {
            node_id, manifests, ..
        } = &node.data
        else {
            return Ok(None);
        };
        let coords_slice = coords.as_slice();
        for mref in manifests {
            if !mref.contains(coords_slice) {
                continue;
            }
            let manifest = self.load_manifest(&mref.manifest_id).await?;
            if let Some(cref) = manifest.get(node_id).and_then(|m| m.get(coords_slice)) {
                return Ok(Some(cref.clone()));
            }
        }
        Ok(None)
    }

    /// The repository's virtual chunk containers, combined with [`UndeclaredContainers`].
    fn check_container(&self, uri: &str) -> Result<(), Error> {
        match (&self.vcc, self.undeclared) {
            (VccPolicy::Declared(prefixes), _) => {
                if prefixes.iter().any(|p| uri_prefix_matches(p, uri)) {
                    Ok(())
                } else if prefixes.is_empty() {
                    Err(Error::forbidden(
                        uri,
                        "virtual chunk target refused: repository explicitly declares an empty virtual_chunk_containers list",
                    ))
                } else {
                    Err(Error::forbidden(
                        uri,
                        "virtual chunk target is outside the repository's declared virtual_chunk_containers",
                    ))
                }
            }
            (VccPolicy::Undeclared, UndeclaredContainers::Deny) => Err(Error::forbidden(
                uri,
                "virtual chunk target refused: repository declares no virtual_chunk_containers (opt in with UndeclaredContainers::EndpointPolicyOnly)",
            )),
            (VccPolicy::Undeclared, UndeclaredContainers::EndpointPolicyOnly) => Ok(()),
        }
    }

    /// `zarr.json` keys resolve from the snapshot with no manifest I/O.
    fn zarr_json_resolved(&self, key: &str) -> Option<Option<ChunkLocation>> {
        let norm = key.trim_matches('/');
        if norm == "zarr.json" || norm.ends_with("/zarr.json") {
            let node_path = norm
                .strip_suffix("zarr.json")
                .unwrap_or("")
                .trim_end_matches('/');
            return Some(
                self.nodes
                    .get(node_path)
                    .map(|n| ChunkLocation::Inline(n.zarr_json.clone())),
            );
        }
        None
    }

    async fn locate(&self, key: &str) -> Result<Option<ChunkLocation>, Error> {
        if let Some(r) = self.zarr_json_resolved(key) {
            return Ok(r);
        }
        let cref = self.lookup_chunk_ref(key).await?;
        self.finish_resolved(cref).map_err(|e| e.or_key(key))
    }

    fn finish_resolved(
        &self,
        cref: Option<DecodedChunkRef>,
    ) -> Result<Option<ChunkLocation>, Error> {
        let Some(cref) = cref else {
            return Ok(None);
        };
        let range = |offset: u64, length: u64| {
            ByteRange::new(offset, length).map_err(|_| {
                Error::invalid_metadata(format!(
                    "manifest chunk range {offset}+{length} overflows u64"
                ))
            })
        };
        Ok(Some(match cref {
            DecodedChunkRef::Inline(b) => ChunkLocation::Inline(b),
            DecodedChunkRef::Native {
                key,
                offset,
                length,
            } => ChunkLocation::Store {
                key,
                range: Some(range(offset, length)?),
            },
            DecodedChunkRef::Virtual {
                location,
                offset,
                length,
                checksum,
            } => {
                let uri = location.map_err(|e| e.replay())?;
                self.check_container(&uri)?;
                let range = Some(range(offset, length)?);
                match checksum {
                    Some(validator) => ChunkLocation::ValidatedExternal {
                        uri,
                        range,
                        validator,
                    },
                    None => ChunkLocation::External { uri, range },
                }
            }
        }))
    }
}

impl<S: Store> ChunkResolver for IcechunkStore<S> {
    fn resolve<'a>(
        &'a self,
        key: &'a str,
    ) -> impl Future<Output = Result<Option<ChunkLocation>, Error>> + MaybeSend {
        self.locate(key)
    }

    /// Fetch each needed manifest at most once per batch, stopping at each key's first hit.
    async fn resolve_many(&self, keys: &[&str]) -> Result<Vec<Option<ChunkLocation>>, Error> {
        VirtualParts::resolve_chunks(self, keys, 16).await
    }
}

impl<S: Store> VirtualParts for IcechunkStore<S> {
    type Backing = S;
    fn ctx(&self) -> ReadCtx<'_, S> {
        ReadCtx {
            backing: &self.backing,
            origin: self.backing.origin(),
            policy: &self.policy,
            limits: &self.limits,
        }
    }

    async fn resolve_chunks(
        &self,
        keys: &[&str],
        concurrency: usize,
    ) -> Result<Vec<Option<ChunkLocation>>, Error> {
        let mut arrays = HashMap::new();
        for (slot, key) in keys.iter().enumerate() {
            let Some((path, node, coords)) = self.parse_chunk_key(key) else {
                continue;
            };
            if let NodeData::Array {
                node_id, manifests, ..
            } = &node.data
            {
                arrays
                    .entry(path)
                    .or_insert_with(|| ArrayBatch::new(node_id, manifests))
                    .push(slot, coords);
            }
        }
        let refs = self
            .lookup_chunk_refs(arrays.into_values().collect(), keys.len(), concurrency)
            .await;
        let mut out = Vec::with_capacity(keys.len());
        for (key, cref) in keys.iter().zip(refs) {
            if let Some(r) = self.zarr_json_resolved(key) {
                out.push(r);
            } else {
                out.push(self.finish_resolved(cref?).map_err(|e| e.or_key(key))?);
            }
        }
        Ok(out)
    }
}

impl<S: Store> Store for IcechunkStore<S> {
    fn get<'a>(
        &'a self,
        key: &'a str,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        get_via(self, key, opts)
    }

    fn origin(&self) -> Origin {
        self.backing.origin()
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
    /// Includes snapshot child node names, `zarr.json` for nodes, and manifest-backed chunk
    /// directories/objects when listing an array or a prefix inside an array's chunk tree.
    /// Group listings perform no manifest I/O; array chunk listings load only the manifests
    /// whose extents overlap `prefix`.
    async fn list_dir(&self, prefix: &str) -> Result<Option<Vec<String>>, Error> {
        let norm = prefix.trim_matches('/');
        let mut names = std::collections::BTreeSet::new();
        if self.nodes.contains_key(norm) {
            names.insert("zarr.json".to_string());
        }
        for path in self.nodes.keys() {
            let rest = if norm.is_empty() {
                Some(path.as_str())
            } else {
                path.strip_prefix(norm).and_then(|r| r.strip_prefix('/'))
            };
            if let Some(first) = rest.and_then(|r| r.split('/').next())
                && !first.is_empty()
            {
                names.insert(first.to_string());
            }
        }
        if let Some((node, rel_subpath)) = self.array_prefix_for(norm) {
            self.list_array_chunks(node, rel_subpath, &mut names)
                .await?;
        }
        Ok(Some(names.into_iter().collect()))
    }

    async fn get_external(
        &self,
        uri: &AuthorizedUri,
        opts: GetOptions<'_>,
    ) -> Result<Option<GetResult>, Error> {
        self.check_container(uri.as_str())?;
        get_external_via(self, uri, opts).await
    }

    async fn get_external_ranges(
        &self,
        uri: &AuthorizedUri,
        ranges: &[ByteRange],
    ) -> Result<Option<Vec<Bytes>>, Error> {
        self.check_container(uri.as_str())?;
        get_external_ranges_via(self, uri, ranges).await
    }
}

#[cfg(test)]
mod tests;
