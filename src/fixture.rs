//! Builders that write Icechunk snapshot / manifest / repo files.
//!
//! Used by the unit tests and the `fuzz/` harness (via the private `__fixtures` feature). Not part
//! of the public API: no stability guarantees.

use crate::error::Error;
use crate::icechunk::{
    COMP_NONE, COMP_ZSTD, FILE_TYPE_MANIFEST, FILE_TYPE_REPO, FILE_TYPE_SNAPSHOT, HEADER_LEN,
    ICECHUNK_MAGIC, IMPL_NAME_LEN,
};

/// Icechunk file type of a snapshot object.
pub const SNAPSHOT_FILE_TYPE: u8 = FILE_TYPE_SNAPSHOT;
/// Icechunk file type of a manifest object.
pub const MANIFEST_FILE_TYPE: u8 = FILE_TYPE_MANIFEST;
/// Icechunk file type of a v2 repo object.
pub const REPO_FILE_TYPE: u8 = FILE_TYPE_REPO;

/// Unpadded uppercase Crockford Base32, as Icechunk encodes object ids.
pub fn encode_crockford(bytes: &[u8]) -> String {
    crate::icechunk::encode_crockford(bytes)
}

/// Unwrap an Icechunk binary envelope: `(spec_version, decoded payload)`.
pub fn unwrap_icechunk_file(
    raw: &[u8],
    expected_file_type: u8,
    max_bytes: usize,
) -> Result<(u8, Vec<u8>), Error> {
    crate::icechunk::unwrap_icechunk_file(raw, expected_file_type, max_bytes)
}

/// Field value for [`FbBuilder::push_table`].
#[derive(Debug, Clone, Copy)]
pub enum FbField<'a> {
    /// Inline `u8` scalar.
    U8(u8),
    /// Inline `u64` scalar.
    U64(u64),
    /// Arbitrary inline bytes (scalar or fixed-size struct).
    Inline(&'a [u8]),
    /// Indirect `uoffset` targeting a previously pushed table, string, or vector.
    Offset(usize),
}

/// Minimal bottom-up FlatBuffers encoder (bytes written right-to-left and reversed on [`Self::finish`]).
///
/// Returned offsets represent byte distances from the end of the buffer and are passed back into
/// [`FbField::Offset`] or [`Self::push_offset_vec`] when constructing parent tables or vectors.
#[derive(Debug, Default)]
pub struct FbBuilder {
    buf: Vec<u8>,
}

impl FbBuilder {
    /// Create a new empty FlatBuffers builder.
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn cur_off(&self) -> usize {
        self.buf.len()
    }

    fn align(&mut self, a: usize) {
        while !self.buf.len().is_multiple_of(a) {
            self.buf.push(0);
        }
    }

    fn write_bytes_rev(&mut self, b: &[u8]) {
        self.buf.extend(b.iter().rev().copied());
    }

    fn pad_to_align_after(&mut self, payload_len: usize, align: usize) {
        let rem = (self.buf.len() + payload_len) % align;
        if rem != 0 {
            self.buf.resize(self.buf.len() + (align - rem), 0);
        }
    }

    /// Push a NUL-terminated raw byte string (allowing arbitrary non-UTF-8 test bytes) and return its offset.
    pub fn push_str_raw(&mut self, bytes: &[u8]) -> usize {
        self.pad_to_align_after(bytes.len() + 1, 4);
        self.buf.push(0);
        self.write_bytes_rev(bytes);
        self.write_bytes_rev(&(bytes.len() as u32).to_le_bytes());
        self.cur_off()
    }

    /// Push a NUL-terminated UTF-8 string and return its offset.
    pub fn push_str(&mut self, s: &str) -> usize {
        self.push_str_raw(s.as_bytes())
    }

    /// Push a byte vector and return its offset.
    pub fn push_bytes(&mut self, b: &[u8]) -> usize {
        self.pad_to_align_after(b.len(), 4);
        self.write_bytes_rev(b);
        self.write_bytes_rev(&(b.len() as u32).to_le_bytes());
        self.cur_off()
    }

    /// Push a `u32` vector and return its offset.
    pub fn push_u32_vec(&mut self, vals: &[u32]) -> usize {
        self.align(4);
        for v in vals.iter().rev() {
            self.write_bytes_rev(&v.to_le_bytes());
        }
        self.write_bytes_rev(&(vals.len() as u32).to_le_bytes());
        self.cur_off()
    }

    /// Push a vector of inline fixed-size structs and return its offset.
    pub fn push_struct_vec(&mut self, items: &[&[u8]]) -> usize {
        self.align(4);
        for it in items.iter().rev() {
            self.write_bytes_rev(it);
        }
        self.write_bytes_rev(&(items.len() as u32).to_le_bytes());
        self.cur_off()
    }

    /// Push a vector of indirect offsets (tables or strings) and return its offset.
    pub fn push_offset_vec(&mut self, targets: &[usize]) -> usize {
        self.align(4);
        for &t in targets.iter().rev() {
            let elem_off = self.cur_off() + 4;
            let rel = (elem_off - t) as u32;
            self.write_bytes_rev(&rel.to_le_bytes());
        }
        self.write_bytes_rev(&(targets.len() as u32).to_le_bytes());
        self.cur_off()
    }

    /// Push a table with `num_slots` 0-based vtable slots and return its offset.
    pub fn push_table(&mut self, num_slots: usize, fields: &[(usize, FbField<'_>)]) -> usize {
        let mut slot_voffs = vec![0u16; num_slots];
        let mut body = Vec::<u8>::new();
        let mut offset_patches: Vec<(usize, usize)> = Vec::new();
        let mut cur_rel = 4usize;

        for &(slot, field) in fields {
            let align = match field {
                FbField::U8(_) => 1,
                FbField::Offset(_) => 4,
                FbField::U64(_) => 8,
                FbField::Inline(b) if b.len() >= 8 => 8,
                FbField::Inline(b) if b.len() >= 4 => 4,
                FbField::Inline(_) => 1,
            };
            let padded = cur_rel.div_ceil(align) * align;
            body.resize(body.len() + (padded - cur_rel), 0);
            cur_rel = padded;
            slot_voffs[slot] = cur_rel as u16;
            match field {
                FbField::U8(v) => {
                    body.push(v);
                    cur_rel += 1;
                }
                FbField::U64(v) => {
                    body.extend_from_slice(&v.to_le_bytes());
                    cur_rel += 8;
                }
                FbField::Inline(b) => {
                    body.extend_from_slice(b);
                    cur_rel += b.len();
                }
                FbField::Offset(target) => {
                    offset_patches.push((cur_rel, target));
                    body.extend_from_slice(&0u32.to_le_bytes());
                    cur_rel += 4;
                }
            }
        }

        self.align(8);
        let tbl_len = 4 + body.len();
        let tbl_start = self.cur_off() + tbl_len;
        for (rel_off, target) in offset_patches {
            let field_off = tbl_start - rel_off;
            let uoff = (field_off - target) as u32;
            body[rel_off - 4..rel_off].copy_from_slice(&uoff.to_le_bytes());
        }
        self.write_bytes_rev(&body);
        let vtable_len = (4 + num_slots * 2) as u16;
        self.write_bytes_rev(&(vtable_len as i32).to_le_bytes());
        let tbl_pos = self.cur_off();

        let mut vt = Vec::with_capacity(vtable_len as usize);
        vt.extend_from_slice(&vtable_len.to_le_bytes());
        vt.extend_from_slice(&(tbl_len as u16).to_le_bytes());
        for s in slot_voffs {
            vt.extend_from_slice(&s.to_le_bytes());
        }
        self.write_bytes_rev(&vt);
        tbl_pos
    }

    /// Finalize the buffer with `root` as the root table offset.
    pub fn finish(mut self, root: usize) -> Vec<u8> {
        let root_uoff = (self.cur_off() + 4 - root) as u32;
        self.write_bytes_rev(&root_uoff.to_le_bytes());
        self.buf.reverse();
        self.buf
    }
}

/// Checksum validator attached to a virtual chunk reference in [`IcechunkTestChunk`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IcechunkTestChecksum {
    /// Strong ETag (`ChunkRef.checksum_etag`, slot 6).
    Etag(String),
    /// Last-modified Unix timestamp in seconds (`ChunkRef.checksum_last_modified`, slot 7).
    LastModified(u32),
}

/// Chunk reference entry for [`build_icechunk_manifest`].
#[derive(Debug, Clone)]
pub enum IcechunkTestChunk {
    /// Inline chunk payload stored directly in the manifest.
    Inline(Vec<u32>, Vec<u8>),
    /// Inline chunk whose payload vector is shared (aliased) with every other `InlineShared`
    /// entry holding the same `Arc`: the manifest stores the bytes once.
    InlineShared(Vec<u32>, std::sync::Arc<Vec<u8>>),
    /// Native chunk object stored under `chunks/<crockford-id>`.
    Native(Vec<u32>, [u8; 12], u64, u64),
    /// Virtual chunk reference pointing at an external URI + byte range.
    Virtual(Vec<u32>, String, u64, u64),
    /// Virtual chunk reference with an explicit checksum validator (ETag or LastModified).
    VirtualChecked(Vec<u32>, String, u64, u64, IcechunkTestChecksum),
    /// Spec-v2 virtual chunk reference whose location is stored in `compressed_location`
    /// (slot 8) as the given bytes: normally a Zstd frame compressed against the manifest's
    /// location dictionary (see [`build_icechunk_manifest_with`]).
    VirtualCompressed(Vec<u32>, Vec<u8>, u64, u64),
    /// Spec-v2 compressed virtual chunk reference with an explicit checksum validator.
    VirtualCompressedChecked(Vec<u32>, Vec<u8>, u64, u64, IcechunkTestChecksum),
}

/// Spec-v2 manifest-level fields for [`build_icechunk_manifest_with`]. The default omits both,
/// like every manifest without compressed locations.
#[derive(Debug, Clone, Default)]
pub struct IcechunkManifestExtras {
    /// `Manifest.location_dictionary` (slot 2): a trained Zstd dictionary.
    pub location_dictionary: Option<Vec<u8>>,
    /// `Manifest.compression_algorithm` (slot 3); absent means the schema default `1`.
    pub compression_algorithm: Option<u8>,
}

/// A single-segment Zstd frame holding `data` (at most 255 bytes) as one raw block. It decodes
/// to `data` whatever dictionary is loaded; with `dictionary_id` the frame header names that
/// dictionary, as frames written by libzstd do.
pub fn zstd_raw_frame(data: &[u8], dictionary_id: Option<u32>) -> Vec<u8> {
    assert!(data.len() <= 255, "zstd_raw_frame holds at most 255 bytes");
    let len = data.len() as u8;
    let mut out = vec![0x28, 0xB5, 0x2F, 0xFD];
    // Frame_Header_Descriptor: Single_Segment (bit 5), Dictionary_ID_Flag 3 = 4-byte id.
    out.push(0x20 | if dictionary_id.is_some() { 0b11 } else { 0 });
    if let Some(id) = dictionary_id {
        out.extend_from_slice(&id.to_le_bytes());
    }
    out.push(len); // Frame_Content_Size
    // Block_Header: Last_Block, Block_Type 0 (raw), Block_Size.
    out.extend_from_slice(&((u32::from(len) << 3) | 1).to_le_bytes()[..3]);
    out.extend_from_slice(data);
    out
}

/// Manifest reference entry for [`IcechunkArraySpec`]: `(manifest_id, chunk_index_ranges)`.
pub type IcechunkManifestRef = ([u8; 12], Vec<(u32, u32)>);

/// Array node specification for [`build_icechunk_snapshot`].
#[derive(Debug, Clone)]
pub struct IcechunkArraySpec {
    /// 8-byte Icechunk node identifier.
    pub node_id: [u8; 8],
    /// Leading-slash path within the repository (e.g. `"/elev"`).
    pub path: String,
    /// Raw Zarr v3 `zarr.json` user-data payload.
    pub zarr_json: Vec<u8>,
    /// Per-axis `(array_len, num_chunks)` pairs.
    pub shape: Vec<(u64, u32)>,
    /// Per-axis dimension names.
    pub dim_names: Vec<String>,
    /// Manifest references covering this array's chunk grid.
    pub manifests: Vec<IcechunkManifestRef>,
}

/// Wrap a FlatBuffers payload in an Icechunk v1 binary header (with optional zstd compression).
pub fn wrap_icechunk_binary(file_type: u8, zstd: bool, fb_payload: &[u8]) -> Vec<u8> {
    wrap_icechunk_binary_versioned(1, file_type, zstd, fb_payload)
}

/// Wrap a FlatBuffers payload in an Icechunk binary header with an explicit `spec_version`
/// (`1` or `2`) and optional zstd compression.
pub fn wrap_icechunk_binary_versioned(
    spec_version: u8,
    file_type: u8,
    zstd: bool,
    fb_payload: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_LEN + fb_payload.len());
    out.extend_from_slice(ICECHUNK_MAGIC);
    let mut impl_name = [b' '; IMPL_NAME_LEN];
    let tag = b"zarr-virtual-test-1.0";
    impl_name[..tag.len()].copy_from_slice(tag);
    out.extend_from_slice(&impl_name);
    out.push(spec_version);
    out.push(file_type);
    out.push(if zstd { COMP_ZSTD } else { COMP_NONE });
    if zstd {
        out.extend_from_slice(&ruzstd::encoding::compress_to_vec(
            fb_payload,
            ruzstd::encoding::CompressionLevel::Fastest,
        ));
    } else {
        out.extend_from_slice(fb_payload);
    }
    out
}

/// Build an Icechunk binary manifest containing one or more `(node_id, chunks)` entries.
pub fn build_icechunk_manifest(
    id: [u8; 12],
    arrays: &[([u8; 8], &[IcechunkTestChunk])],
) -> Vec<u8> {
    build_icechunk_manifest_with(id, arrays, &IcechunkManifestExtras::default())
}

/// [`build_icechunk_manifest`] plus the spec-v2 manifest-level `extras` (spec v1 envelope).
pub fn build_icechunk_manifest_with(
    id: [u8; 12],
    arrays: &[([u8; 8], &[IcechunkTestChunk])],
    extras: &IcechunkManifestExtras,
) -> Vec<u8> {
    build_icechunk_manifest_versioned(1, id, arrays, extras)
}

/// [`build_icechunk_manifest_with`] with an explicit binary header `spec_version` (`1` or `2`).
pub fn build_icechunk_manifest_versioned(
    spec_version: u8,
    id: [u8; 12],
    arrays: &[([u8; 8], &[IcechunkTestChunk])],
    extras: &IcechunkManifestExtras,
) -> Vec<u8> {
    let mut fb = FbBuilder::new();
    let mut shared: Vec<(*const Vec<u8>, usize)> = Vec::new();
    let arr_tabs: Vec<usize> = arrays
        .iter()
        .map(|(node_id, chunks)| {
            let cref_tabs: Vec<usize> = chunks
                .iter()
                .map(|ch| match ch {
                    IcechunkTestChunk::Inline(idx, data) => {
                        let ip = fb.push_u32_vec(idx);
                        let dp = fb.push_bytes(data);
                        fb.push_table(2, &[(0, FbField::Offset(ip)), (1, FbField::Offset(dp))])
                    }
                    IcechunkTestChunk::InlineShared(idx, data) => {
                        let ip = fb.push_u32_vec(idx);
                        let key = std::sync::Arc::as_ptr(data);
                        let dp = match shared.iter().find(|(k, _)| *k == key) {
                            Some(&(_, dp)) => dp,
                            None => {
                                let dp = fb.push_bytes(data);
                                shared.push((key, dp));
                                dp
                            }
                        };
                        fb.push_table(2, &[(0, FbField::Offset(ip)), (1, FbField::Offset(dp))])
                    }
                    IcechunkTestChunk::Native(idx, cid, off, len) => {
                        let ip = fb.push_u32_vec(idx);
                        fb.push_table(
                            5,
                            &[
                                (0, FbField::Offset(ip)),
                                (2, FbField::U64(*off)),
                                (3, FbField::U64(*len)),
                                (4, FbField::Inline(cid)),
                            ],
                        )
                    }
                    IcechunkTestChunk::Virtual(idx, loc, off, len) => {
                        let ip = fb.push_u32_vec(idx);
                        let lp = fb.push_str(loc);
                        fb.push_table(
                            6,
                            &[
                                (0, FbField::Offset(ip)),
                                (2, FbField::U64(*off)),
                                (3, FbField::U64(*len)),
                                (5, FbField::Offset(lp)),
                            ],
                        )
                    }
                    IcechunkTestChunk::VirtualChecked(idx, loc, off, len, checksum) => {
                        let ip = fb.push_u32_vec(idx);
                        let lp = fb.push_str(loc);
                        match checksum {
                            IcechunkTestChecksum::Etag(etag) => {
                                let ep = fb.push_str(etag);
                                fb.push_table(
                                    7,
                                    &[
                                        (0, FbField::Offset(ip)),
                                        (2, FbField::U64(*off)),
                                        (3, FbField::U64(*len)),
                                        (5, FbField::Offset(lp)),
                                        (6, FbField::Offset(ep)),
                                    ],
                                )
                            }
                            IcechunkTestChecksum::LastModified(ts) => {
                                let ts_bytes = ts.to_le_bytes();
                                fb.push_table(
                                    8,
                                    &[
                                        (0, FbField::Offset(ip)),
                                        (2, FbField::U64(*off)),
                                        (3, FbField::U64(*len)),
                                        (5, FbField::Offset(lp)),
                                        (7, FbField::Inline(&ts_bytes)),
                                    ],
                                )
                            }
                        }
                    }
                    IcechunkTestChunk::VirtualCompressed(idx, compressed, off, len) => {
                        let ip = fb.push_u32_vec(idx);
                        let cp = fb.push_bytes(compressed);
                        fb.push_table(
                            9,
                            &[
                                (0, FbField::Offset(ip)),
                                (2, FbField::U64(*off)),
                                (3, FbField::U64(*len)),
                                (8, FbField::Offset(cp)),
                            ],
                        )
                    }
                    IcechunkTestChunk::VirtualCompressedChecked(
                        idx,
                        compressed,
                        off,
                        len,
                        checksum,
                    ) => {
                        let ip = fb.push_u32_vec(idx);
                        let cp = fb.push_bytes(compressed);
                        match checksum {
                            IcechunkTestChecksum::Etag(etag) => {
                                let ep = fb.push_str(etag);
                                fb.push_table(
                                    9,
                                    &[
                                        (0, FbField::Offset(ip)),
                                        (2, FbField::U64(*off)),
                                        (3, FbField::U64(*len)),
                                        (6, FbField::Offset(ep)),
                                        (8, FbField::Offset(cp)),
                                    ],
                                )
                            }
                            IcechunkTestChecksum::LastModified(ts) => {
                                let ts_bytes = ts.to_le_bytes();
                                fb.push_table(
                                    9,
                                    &[
                                        (0, FbField::Offset(ip)),
                                        (2, FbField::U64(*off)),
                                        (3, FbField::U64(*len)),
                                        (7, FbField::Inline(&ts_bytes)),
                                        (8, FbField::Offset(cp)),
                                    ],
                                )
                            }
                        }
                    }
                })
                .collect();
            let crefs_vec = fb.push_offset_vec(&cref_tabs);
            fb.push_table(
                2,
                &[
                    (0, FbField::Inline(node_id)),
                    (1, FbField::Offset(crefs_vec)),
                ],
            )
        })
        .collect();
    let arrs_vec = fb.push_offset_vec(&arr_tabs);
    let dictionary = extras
        .location_dictionary
        .as_deref()
        .map(|d| fb.push_bytes(d));
    let mut fields = vec![(0, FbField::Inline(&id)), (1, FbField::Offset(arrs_vec))];
    if let Some(d) = dictionary {
        fields.push((2, FbField::Offset(d)));
    }
    if let Some(a) = extras.compression_algorithm {
        fields.push((3, FbField::U8(a)));
    }
    // Two slots unless a spec-v2 field is present, like a manifest written before spec v2.
    let slots = if fields.len() > 2 { 4 } else { 2 };
    let root = fb.push_table(slots, &fields);
    wrap_icechunk_binary_versioned(spec_version, FILE_TYPE_MANIFEST, true, &fb.finish(root))
}

/// Build an Icechunk binary snapshot containing a root group and the given arrays (spec v1 envelope).
pub fn build_icechunk_snapshot(
    snap_id: [u8; 12],
    root_attrs_json: &[u8],
    arrays: &[IcechunkArraySpec],
) -> Vec<u8> {
    build_icechunk_snapshot_versioned(1, snap_id, root_attrs_json, arrays)
}

/// [`build_icechunk_snapshot`] with an explicit binary header `spec_version` (`1` or `2`).
pub fn build_icechunk_snapshot_versioned(
    spec_version: u8,
    snap_id: [u8; 12],
    root_attrs_json: &[u8],
    arrays: &[IcechunkArraySpec],
) -> Vec<u8> {
    let mut fb = FbBuilder::new();
    let (rp, rud, gt) = (
        fb.push_str("/"),
        fb.push_bytes(root_attrs_json),
        fb.push_table(1, &[]),
    );
    let mut node_tabs = vec![fb.push_table(
        5,
        &[
            (0, FbField::Inline(&[0u8; 8])),
            (1, FbField::Offset(rp)),
            (2, FbField::Offset(rud)),
            (3, FbField::U8(2)), // Group = 2
            (4, FbField::Offset(gt)),
        ],
    )];

    for arr in arrays {
        let dim_bytes: Vec<[u8; 16]> = arr
            .shape
            .iter()
            .map(|&(len, nc)| {
                let mut b = [0u8; 16];
                b[0..8].copy_from_slice(&len.to_le_bytes());
                b[8..12].copy_from_slice(&nc.to_le_bytes());
                b
            })
            .collect();
        let dim_slices: Vec<&[u8]> = dim_bytes.iter().map(|b| b.as_slice()).collect();
        let shape_vec = fb.push_struct_vec(&dim_slices);

        let dn_tabs: Vec<usize> = arr
            .dim_names
            .iter()
            .map(|name| {
                let np = fb.push_str(name);
                fb.push_table(1, &[(0, FbField::Offset(np))])
            })
            .collect();
        let dn_vec = fb.push_offset_vec(&dn_tabs);

        let mr_tabs: Vec<usize> = arr
            .manifests
            .iter()
            .map(|(mid, extents)| {
                let ex_bytes: Vec<[u8; 8]> = extents
                    .iter()
                    .map(|&(from, to)| {
                        let mut b = [0u8; 8];
                        b[0..4].copy_from_slice(&from.to_le_bytes());
                        b[4..8].copy_from_slice(&to.to_le_bytes());
                        b
                    })
                    .collect();
                let ex_slices: Vec<&[u8]> = ex_bytes.iter().map(|b| b.as_slice()).collect();
                let ex_vec = fb.push_struct_vec(&ex_slices);
                fb.push_table(
                    2,
                    &[(0, FbField::Inline(mid)), (1, FbField::Offset(ex_vec))],
                )
            })
            .collect();
        let mr_vec = fb.push_offset_vec(&mr_tabs);

        let arr_data = fb.push_table(
            3,
            &[
                (0, FbField::Offset(shape_vec)),
                (1, FbField::Offset(dn_vec)),
                (2, FbField::Offset(mr_vec)),
            ],
        );
        let (p_str, ud) = (fb.push_str(&arr.path), fb.push_bytes(&arr.zarr_json));
        node_tabs.push(fb.push_table(
            5,
            &[
                (0, FbField::Inline(&arr.node_id)),
                (1, FbField::Offset(p_str)),
                (2, FbField::Offset(ud)),
                (3, FbField::U8(1)), // Array = 1
                (4, FbField::Offset(arr_data)),
            ],
        ));
    }

    let nodes_vec = fb.push_offset_vec(&node_tabs);
    let snap_tab = fb.push_table(
        3,
        &[
            (0, FbField::Inline(&snap_id)),
            (2, FbField::Offset(nodes_vec)),
        ],
    );
    wrap_icechunk_binary_versioned(spec_version, FILE_TYPE_SNAPSHOT, true, &fb.finish(snap_tab))
}

/// Specification for building a genuinely versioned Icechunk spec-v2 `repo` metadata file.
#[derive(Debug, Clone, Default)]
pub struct IcechunkRepoV2Spec<'a> {
    /// Snapshot ids referenced by `branches` and `tags` (slot 4).
    pub snaps: &'a [[u8; 12]],
    /// `(branch_name, snapshot_index)` pairs (slot 2).
    pub branches: &'a [(&'a str, u32)],
    /// `(tag_name, snapshot_index)` pairs (slot 1).
    pub tags: &'a [(&'a str, u32)],
    /// Optional `virtual_chunk_containers` embedded as FlexBuffers in slot 9:
    /// - `None`: omit slot 9 (`Undeclared`)
    /// - `Some(&[])`: declare an empty container map (deny all virtual targets)
    /// - `Some(prefixes)`: declare each prefix as a virtual chunk container
    pub virtual_chunk_containers: Option<&'a [&'a str]>,
}

fn store_kind_for_prefix(prefix: &str) -> &'static str {
    let lower = prefix.to_ascii_lowercase();
    if lower.starts_with("s3://") {
        "s3"
    } else if lower.starts_with("gs://") {
        "gcs"
    } else if lower.starts_with("az://")
        || lower.starts_with("abfs://")
        || lower.starts_with("abfss://")
    {
        "azure"
    } else if lower.starts_with("file://") {
        "local_filesystem"
    } else {
        "http"
    }
}

fn encode_v2_vcc_flexbuffer(prefixes: &[&str]) -> Vec<u8> {
    use crate::flatbuffers::flex_test::{Flex, MAP, STRING};

    let mut flex = Flex::default();
    let mut sorted: Vec<&str> = prefixes.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut container_entries = Vec::with_capacity(sorted.len());
    for prefix in sorted {
        // Spec-conformant VirtualChunkContainer map with sorted keys:
        // `name`, `store`, `url_prefix`.
        let name_k = flex.key("name");
        let name_v = flex.string(prefix);

        let kind_k = flex.key(store_kind_for_prefix(prefix));
        let kind_cfg = flex.map(&[]);
        let store_map = flex.map(&[(kind_k, MAP, kind_cfg)]);
        let store_k = flex.key("store");

        let up_k = flex.key("url_prefix");
        let up_v = flex.string(prefix);

        let container_map = flex.map(&[
            (name_k, STRING, name_v),
            (store_k, MAP, store_map),
            (up_k, STRING, up_v),
        ]);
        let k = flex.key(prefix);
        container_entries.push((k, MAP, container_map));
    }
    let vcc_map = flex.map(&container_entries);
    let vcc_key = flex.key("virtual_chunk_containers");
    let root = flex.map(&[(vcc_key, MAP, vcc_map)]);
    flex.finish(root)
}

/// Build an Icechunk spec-v2 `repo` metadata file referencing `snaps` and `branches`.
pub fn build_icechunk_repo_v2(snaps: &[[u8; 12]], branches: &[(&str, u32)]) -> Vec<u8> {
    build_icechunk_repo_v2_with(&IcechunkRepoV2Spec {
        snaps,
        branches,
        tags: &[],
        virtual_chunk_containers: None,
    })
}

/// Build a genuinely versioned, spec-conformant Icechunk spec-v2 `repo` metadata file with
/// optional tags and embedded `virtual_chunk_containers` FlexBuffers config (slot 9).
pub fn build_icechunk_repo_v2_with(spec: &IcechunkRepoV2Spec<'_>) -> Vec<u8> {
    let mut fb = FbBuilder::new();
    let snap_tabs: Vec<usize> = spec
        .snaps
        .iter()
        .enumerate()
        .map(|(i, sid)| {
            let msg = fb.push_str(&format!("snapshot-{i}"));
            let parent_off = (-1i32).to_le_bytes();
            fb.push_table(
                4,
                &[
                    (0, FbField::Inline(sid)),
                    (1, FbField::Inline(&parent_off)),
                    (2, FbField::U64(0)),
                    (3, FbField::Offset(msg)),
                ],
            )
        })
        .collect();
    let snap_vec = fb.push_offset_vec(&snap_tabs);
    let push_refs = |fb: &mut FbBuilder, refs: &[(&str, u32)]| -> usize {
        let tabs: Vec<usize> = refs
            .iter()
            .map(|(name, idx)| {
                let np = fb.push_str(name);
                fb.push_table(
                    2,
                    &[
                        (0, FbField::Offset(np)),
                        (1, FbField::Inline(&idx.to_le_bytes())),
                    ],
                )
            })
            .collect();
        fb.push_offset_vec(&tabs)
    };
    // Required vectors in Icechunk v2 `Repo`: tags (slot 1), branches (slot 2),
    // deleted_tags (slot 3), snapshots (slot 4), status (slot 5), latest_updates (slot 6).
    let tag_vec = push_refs(&mut fb, spec.tags);
    let branch_vec = push_refs(&mut fb, spec.branches);
    let deleted_tags_vec = fb.push_offset_vec(&[]);
    let status_tab = fb.push_table(2, &[(0, FbField::U8(0)), (1, FbField::U64(0))]);
    let latest_updates_vec = fb.push_offset_vec(&[]);
    let config_off = spec.virtual_chunk_containers.map(|prefixes| {
        let blob = encode_v2_vcc_flexbuffer(prefixes);
        fb.push_bytes(&blob)
    });
    let mut fields = vec![
        (0, FbField::U8(2)), // inner Repo.spec_version = 2
        (1, FbField::Offset(tag_vec)),
        (2, FbField::Offset(branch_vec)),
        (3, FbField::Offset(deleted_tags_vec)),
        (4, FbField::Offset(snap_vec)),
        (5, FbField::Offset(status_tab)),
        (6, FbField::Offset(latest_updates_vec)),
    ];
    if let Some(cfg) = config_off {
        fields.push((9, FbField::Offset(cfg)));
    }
    let slots = if config_off.is_some() { 10 } else { 7 };
    let root = fb.push_table(slots, &fields);
    wrap_icechunk_binary_versioned(2, FILE_TYPE_REPO, true, &fb.finish(root))
}
