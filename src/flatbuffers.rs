//! Minimal zero-dependency, bounds-checked FlatBuffers table reader for Icechunk metadata files.
//!
//! Validates vtables, indirect offsets, vectors, and UTF-8 strings using only safe slice access.

use std::fmt;

/// Error returned when a FlatBuffers payload is truncated, out of bounds, or
/// contains invalid UTF-8.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FbError(String);

impl FbError {
    /// Construct a new FlatBuffers decoding error with a human-readable detail.
    #[must_use]
    pub(crate) fn new(detail: impl Into<String>) -> Self {
        Self(detail.into())
    }

    /// Consume the error and return the detail string.
    #[must_use]
    pub(crate) fn into_detail(self) -> String {
        self.0
    }
}

impl fmt::Display for FbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for FbError {}

/// Read a fixed-size little-endian byte array at `off`.
pub(crate) fn read_le_bytes<const N: usize>(
    buf: &[u8],
    off: usize,
    what: &str,
) -> Result<[u8; N], FbError> {
    buf.get(off..)
        .and_then(|s| s.first_chunk::<N>())
        .copied()
        .ok_or_else(|| FbError::new(format!("FlatBuffers {what} out of bounds")))
}

/// Read a little-endian `u32` at `off`.
pub(crate) fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, FbError> {
    Ok(u32::from_le_bytes(read_le_bytes::<4>(buf, off, "u32")?))
}

/// Read a little-endian `u64` at `off`.
pub(crate) fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, FbError> {
    Ok(u64::from_le_bytes(read_le_bytes::<8>(buf, off, "u64")?))
}

/// A validated view of a FlatBuffers table inside a byte buffer.
///
/// Field accessors take a 0-based `slot` index (corresponding to vtable byte
/// offset `4 + slot * 2`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct FbTable<'a> {
    buf: &'a [u8],
    pos: usize,
    vtable: usize,
    vtable_len: usize,
}

/// Borrowed offset vector. Only the vector extent is checked up front.
#[derive(Debug, Default)]
pub(crate) struct TableVecIter<'a> {
    buf: &'a [u8],
    base: usize,
    offsets: &'a [[u8; 4]],
}

impl TableVecIter<'_> {
    pub(crate) fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }
}

impl<'a> Iterator for TableVecIter<'a> {
    type Item = Result<FbTable<'a>, FbError>;

    fn next(&mut self) -> Option<Self::Item> {
        let (offset, rest) = self.offsets.split_first()?;
        let pos = self.base;
        self.offsets = rest;
        self.base += 4; // Within the payload checked by follow_vec_bytes.
        Some(
            pos.checked_add(u32::from_le_bytes(*offset) as usize)
                .ok_or_else(|| FbError::new("FlatBuffers element offset overflow"))
                .and_then(|target| FbTable::at(self.buf, target)),
        )
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.offsets.len();
        (len, Some(len))
    }
}

impl ExactSizeIterator for TableVecIter<'_> {}

impl<'a> FbTable<'a> {
    /// Open the root table of a FlatBuffers payload.
    pub(crate) fn root(buf: &'a [u8]) -> Result<Self, FbError> {
        if buf.len() < 8 {
            return Err(FbError::new(
                "FlatBuffers payload truncated before root offset",
            ));
        }
        let root_off = read_u32_le(buf, 0)? as usize;
        Self::at(buf, root_off)
    }

    /// Open a table located at byte offset `pos`, validating its vtable header.
    pub(crate) fn at(buf: &'a [u8], pos: usize) -> Result<Self, FbError> {
        let soff = i32::from_le_bytes(read_le_bytes::<4>(buf, pos, "table offset")?);
        let vtable = (pos as isize)
            .checked_sub(soff as isize)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| FbError::new("FlatBuffers vtable offset out of bounds"))?;
        let vtable_len =
            u16::from_le_bytes(read_le_bytes::<2>(buf, vtable, "vtable header")?) as usize;
        if vtable_len < 4 || vtable.checked_add(vtable_len).is_none_or(|e| e > buf.len()) {
            return Err(FbError::new("FlatBuffers vtable length out of bounds"));
        }
        Ok(Self {
            buf,
            pos,
            vtable,
            vtable_len,
        })
    }

    /// Return the buffer offset of 0-based field `slot`, or `None` if absent.
    pub(crate) fn field_pos(&self, slot: usize) -> Result<Option<usize>, FbError> {
        let entry = 4 + slot * 2;
        if entry + 2 > self.vtable_len {
            return Ok(None);
        }
        let voff = u16::from_le_bytes(read_le_bytes::<2>(
            self.buf,
            self.vtable + entry,
            "vtable entry",
        )?) as usize;
        if voff == 0 {
            return Ok(None);
        }
        let p = self
            .pos
            .checked_add(voff)
            .filter(|&p| p < self.buf.len())
            .ok_or_else(|| FbError::new("FlatBuffers field offset out of bounds"))?;
        Ok(Some(p))
    }

    /// Read a `u8` scalar field, returning `default` if absent.
    pub(crate) fn get_u8(&self, slot: usize, default: u8) -> Result<u8, FbError> {
        Ok(match self.field_pos(slot)? {
            Some(p) => self.buf[p],
            None => default,
        })
    }

    /// Read a `u32` scalar field, returning `default` if absent.
    pub(crate) fn get_u32(&self, slot: usize, default: u32) -> Result<u32, FbError> {
        match self.field_pos(slot)? {
            Some(p) => read_u32_le(self.buf, p),
            None => Ok(default),
        }
    }

    /// Read a `u32` scalar field, returning `None` if absent from the vtable.
    pub(crate) fn get_u32_opt(&self, slot: usize) -> Result<Option<u32>, FbError> {
        match self.field_pos(slot)? {
            Some(p) => read_u32_le(self.buf, p).map(Some),
            None => Ok(None),
        }
    }

    /// Read a `u64` scalar field, returning `default` if absent.
    pub(crate) fn get_u64(&self, slot: usize, default: u64) -> Result<u64, FbError> {
        match self.field_pos(slot)? {
            Some(p) => read_u64_le(self.buf, p),
            None => Ok(default),
        }
    }

    /// Read an inline fixed-size struct field of `N` bytes, or `None` if absent.
    pub(crate) fn get_bytes_inline<const N: usize>(
        &self,
        slot: usize,
    ) -> Result<Option<[u8; N]>, FbError> {
        match self.field_pos(slot)? {
            Some(p) => Ok(Some(read_le_bytes::<N>(self.buf, p, "inline struct")?)),
            None => Ok(None),
        }
    }

    fn follow_uoffset(&self, slot: usize) -> Result<Option<usize>, FbError> {
        let Some(p) = self.field_pos(slot)? else {
            return Ok(None);
        };
        let off = read_u32_le(self.buf, p)? as usize;
        let target = p
            .checked_add(off)
            .filter(|&t| t <= self.buf.len())
            .ok_or_else(|| FbError::new("FlatBuffers indirect offset out of bounds"))?;
        Ok(Some(target))
    }

    fn follow_vec_bytes(
        &self,
        slot: usize,
        elem_size: usize,
        kind: &str,
    ) -> Result<Option<(usize, &'a [u8])>, FbError> {
        let Some(target) = self.follow_uoffset(slot)? else {
            return Ok(None);
        };
        let len = read_u32_le(self.buf, target)? as usize;
        let byte_len = len
            .checked_mul(elem_size)
            .ok_or_else(|| FbError::new(format!("FlatBuffers {kind} overflow")))?;
        let base = target + 4;
        let slice = base
            .checked_add(byte_len)
            .and_then(|end| self.buf.get(base..end))
            .ok_or_else(|| FbError::new(format!("FlatBuffers {kind} payload out of bounds")))?;
        Ok(Some((base, slice)))
    }

    /// Read a borrowed UTF-8 string field, or `None` if absent.
    pub(crate) fn get_str(&self, slot: usize) -> Result<Option<&'a str>, FbError> {
        let Some((_, bytes)) = self.follow_vec_bytes(slot, 1, "string")? else {
            return Ok(None);
        };
        std::str::from_utf8(bytes)
            .map(Some)
            .map_err(|e| FbError::new(format!("FlatBuffers string is not valid UTF-8: {e}")))
    }

    /// Read a nested table field, or `None` if absent.
    pub(crate) fn get_table(&self, slot: usize) -> Result<Option<Self>, FbError> {
        let Some(target) = self.follow_uoffset(slot)? else {
            return Ok(None);
        };
        Self::at(self.buf, target).map(Some)
    }

    /// Read a byte vector field, or `None` if absent.
    pub(crate) fn get_bytes_vec(&self, slot: usize) -> Result<Option<&'a [u8]>, FbError> {
        Ok(self
            .follow_vec_bytes(slot, 1, "byte vector")?
            .map(|(_, s)| s))
    }

    /// Read the raw little-endian bytes of a `u32` vector without allocating.
    pub(crate) fn get_u32_vec_bytes(&self, slot: usize) -> Result<Option<&'a [u8]>, FbError> {
        Ok(self.follow_vec_bytes(slot, 4, "u32 vec")?.map(|(_, s)| s))
    }

    /// Read a vector of `u32` values, returning `None` if the field is absent from the vtable.
    #[cfg(test)]
    pub(crate) fn get_u32_vec_opt(&self, slot: usize) -> Result<Option<Vec<u32>>, FbError> {
        let Some(slice) = self.get_u32_vec_bytes(slot)? else {
            return Ok(None);
        };
        Ok(Some(
            slice
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect(),
        ))
    }

    /// Read the raw bytes of a vector of fixed-size inline structs without allocating.
    pub(crate) fn get_struct_vec_bytes(
        &self,
        slot: usize,
        elem_size: usize,
    ) -> Result<&'a [u8], FbError> {
        if elem_size == 0 {
            return Err(FbError::new(
                "FlatBuffers struct elem_size must be non-zero",
            ));
        }
        Ok(self
            .follow_vec_bytes(slot, elem_size, "struct vec")?
            .map_or(&[][..], |(_, s)| s))
    }

    /// Check the vector extent now and validate each nested table on iteration.
    pub(crate) fn get_table_vec_opt(
        &self,
        slot: usize,
    ) -> Result<Option<TableVecIter<'a>>, FbError> {
        Ok(self
            .follow_vec_bytes(slot, 4, "table vec")?
            .map(|(base, bytes)| TableVecIter {
                buf: self.buf,
                base,
                offsets: bytes.as_chunks::<4>().0,
            }))
    }

    /// Read a vector of nested tables (empty if absent).
    pub(crate) fn get_table_vec(&self, slot: usize) -> Result<TableVecIter<'a>, FbError> {
        Ok(self.get_table_vec_opt(slot)?.unwrap_or_default())
    }
}

// ============================================================================
// Minimal bounds-checked FlexBuffers reader (for Icechunk v2 embedded config)
// ============================================================================

const FBT_NULL: u8 = 0;
const FBT_KEY: u8 = 4;
const FBT_STRING: u8 = 5;
const FBT_MAP: u8 = 9;
const FBT_VECTOR: u8 = 10;

fn flex_read_uint(buf: &[u8], off: usize, width: usize) -> Result<usize, FbError> {
    match width {
        1 => buf
            .get(off)
            .copied()
            .map(usize::from)
            .ok_or_else(|| FbError::new("FlexBuffers u8 out of bounds")),
        2 => Ok(u16::from_le_bytes(read_le_bytes::<2>(buf, off, "FlexBuffers u16")?) as usize),
        4 => Ok(u32::from_le_bytes(read_le_bytes::<4>(buf, off, "FlexBuffers u32")?) as usize),
        8 => {
            let v = u64::from_le_bytes(read_le_bytes::<8>(buf, off, "FlexBuffers u64")?);
            usize::try_from(v).map_err(|_| FbError::new("FlexBuffers u64 overflows usize"))
        }
        _ => Err(FbError::new("FlexBuffers invalid byte width")),
    }
}

/// Shared work budget for decoding FlexBuffers map keys.
///
/// Map keys are NUL-terminated and addressed by offset, so a hostile payload can point many
/// entries (or many aliased maps) at overlapping spans of one long, late-terminated key and make
/// naive decoding quadratic. Each validated key span is memoized by its start offset, and every
/// fresh byte scanned plus every entry visited is charged against a budget of `buf.len()`. Honest
/// encoders write each key once and each map entry occupies distinct bytes, so well-formed
/// payloads never come close to the budget.
#[derive(Debug)]
pub(crate) struct FlexKeyScan<'a> {
    remaining: usize,
    memo: std::collections::HashMap<usize, &'a str>,
}

impl<'a> FlexKeyScan<'a> {
    /// A fresh budget for decoding keys of `buf`.
    pub(crate) fn new(buf: &'a [u8]) -> Self {
        Self {
            remaining: buf.len(),
            memo: std::collections::HashMap::new(),
        }
    }

    fn charge(&mut self, cost: usize) -> Result<(), FbError> {
        self.remaining = self.remaining.checked_sub(cost).ok_or_else(|| {
            FbError::new("FlexBuffers map keys exceed scan budget (aliased or overlapping keys)")
        })?;
        Ok(())
    }

    fn key_at(&mut self, buf: &'a [u8], start: usize) -> Result<&'a str, FbError> {
        if let Some(key) = self.memo.get(&start) {
            return Ok(key);
        }
        let tail = buf
            .get(start..)
            .ok_or_else(|| FbError::new("FlexBuffers key offset out of bounds"))?;
        // Never scan further than the remaining budget allows.
        let window = &tail[..tail.len().min(self.remaining)];
        let nul = match window.iter().position(|&b| b == 0) {
            Some(nul) => nul,
            None if window.len() < tail.len() => {
                return Err(FbError::new(
                    "FlexBuffers map keys exceed scan budget (aliased or overlapping keys)",
                ));
            }
            None => return Err(FbError::new("FlexBuffers key missing NUL terminator")),
        };
        self.charge(nul)?;
        let key = flex_read_key_at(buf, start, nul)?;
        self.memo.insert(start, key);
        Ok(key)
    }
}

fn flex_find_nul(buf: &[u8], start: usize) -> Result<usize, FbError> {
    buf.get(start..)
        .ok_or_else(|| FbError::new("FlexBuffers key offset out of bounds"))?
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| FbError::new("FlexBuffers key missing NUL terminator"))
}

fn flex_read_key_at(buf: &[u8], start: usize, nul: usize) -> Result<&str, FbError> {
    let tail = &buf[start..];
    std::str::from_utf8(&tail[..nul])
        .map_err(|e| FbError::new(format!("FlexBuffers key is not valid UTF-8: {e}")))
}

/// A validated view of one value inside a FlexBuffers payload.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FlexRef<'a> {
    buf: &'a [u8],
    pos: usize,
    parent_width: usize,
    packed_type: u8,
}

impl<'a> FlexRef<'a> {
    /// Open the root value of a FlexBuffers payload.
    pub(crate) fn root(buf: &'a [u8]) -> Result<Self, FbError> {
        if buf.len() < 3 {
            return Err(FbError::new("FlexBuffers payload truncated"));
        }
        let byte_width = usize::from(buf[buf.len() - 1]);
        if !matches!(byte_width, 1 | 2 | 4 | 8) {
            return Err(FbError::new("FlexBuffers invalid root byte width"));
        }
        let packed_type = buf[buf.len() - 2];
        let pos = buf
            .len()
            .checked_sub(2 + byte_width)
            .ok_or_else(|| FbError::new("FlexBuffers payload shorter than root value"))?;
        Ok(Self {
            buf,
            pos,
            parent_width: byte_width,
            packed_type,
        })
    }

    #[inline]
    fn ftype(&self) -> u8 {
        self.packed_type >> 2
    }

    #[inline]
    fn elem_width(&self) -> usize {
        1usize << (self.packed_type & 3)
    }

    fn follow_indirect(&self) -> Result<usize, FbError> {
        let rel = flex_read_uint(self.buf, self.pos, self.parent_width)?;
        self.pos
            .checked_sub(rel)
            .ok_or_else(|| FbError::new("FlexBuffers indirect offset out of bounds"))
    }

    /// Whether this value is FlexBuffers `Null`.
    #[inline]
    pub(crate) fn is_null(&self) -> bool {
        self.ftype() == FBT_NULL
    }

    /// Read this value as a UTF-8 string (`String` or `Key`), or `None` if it has another type.
    pub(crate) fn as_str(&self) -> Result<Option<&'a str>, FbError> {
        match self.ftype() {
            FBT_KEY => {
                let start = self.follow_indirect()?;
                let nul = flex_find_nul(self.buf, start)?;
                flex_read_key_at(self.buf, start, nul).map(Some)
            }
            FBT_STRING => {
                let start = self.follow_indirect()?;
                let bw = self.elem_width();
                let len_pos = start
                    .checked_sub(bw)
                    .ok_or_else(|| FbError::new("FlexBuffers string length out of bounds"))?;
                let len = flex_read_uint(self.buf, len_pos, bw)?;
                let slice = start
                    .checked_add(len)
                    .and_then(|end| self.buf.get(start..end))
                    .ok_or_else(|| FbError::new("FlexBuffers string payload out of bounds"))?;
                std::str::from_utf8(slice).map(Some).map_err(|e| {
                    FbError::new(format!("FlexBuffers string is not valid UTF-8: {e}"))
                })
            }
            _ => Ok(None),
        }
    }

    /// Read all `(key, value)` entries if this value is a FlexBuffers map, or `None` otherwise.
    ///
    /// Key decoding and entry visits are charged against `scan`; share one [`FlexKeyScan`]
    /// across every map decoded from the same payload.
    pub(crate) fn map_entries(
        &self,
        scan: &mut FlexKeyScan<'a>,
    ) -> Result<Option<Vec<(&'a str, Self)>>, FbError> {
        if self.ftype() != FBT_MAP {
            return Ok(None);
        }
        let vec_off = self.follow_indirect()?;
        let bw = self.elem_width();
        let keys_rel_pos = vec_off
            .checked_sub(3 * bw)
            .ok_or_else(|| FbError::new("FlexBuffers map header out of bounds"))?;
        let keys_bw_pos = vec_off - 2 * bw;
        let len_pos = vec_off - bw;
        let keys_rel = flex_read_uint(self.buf, keys_rel_pos, bw)?;
        let keys_bw = flex_read_uint(self.buf, keys_bw_pos, bw)?;
        if !matches!(keys_bw, 1 | 2 | 4 | 8) {
            return Err(FbError::new("FlexBuffers map key width invalid"));
        }
        let mlen = flex_read_uint(self.buf, len_pos, bw)?;
        let keys_off = keys_rel_pos
            .checked_sub(keys_rel)
            .ok_or_else(|| FbError::new("FlexBuffers map keys offset out of bounds"))?;
        let keys_bytes = mlen
            .checked_mul(keys_bw)
            .ok_or_else(|| FbError::new("FlexBuffers map keys length overflow"))?;
        if keys_off
            .checked_add(keys_bytes)
            .is_none_or(|end| end > self.buf.len())
        {
            return Err(FbError::new("FlexBuffers map keys vector out of bounds"));
        }
        let vals_bytes = mlen
            .checked_mul(bw)
            .ok_or_else(|| FbError::new("FlexBuffers map values length overflow"))?;
        let types_off = vec_off
            .checked_add(vals_bytes)
            .ok_or_else(|| FbError::new("FlexBuffers map types offset overflow"))?;
        if types_off
            .checked_add(mlen)
            .is_none_or(|end| end > self.buf.len())
        {
            return Err(FbError::new("FlexBuffers map types vector out of bounds"));
        }
        scan.charge(mlen)?;
        let mut out = Vec::with_capacity(mlen);
        for i in 0..mlen {
            let k_pos = keys_off + i * keys_bw;
            let k_rel = flex_read_uint(self.buf, k_pos, keys_bw)?;
            let k_start = k_pos
                .checked_sub(k_rel)
                .ok_or_else(|| FbError::new("FlexBuffers map key pointer out of bounds"))?;
            let key = scan.key_at(self.buf, k_start)?;
            let val_pt = self.buf[types_off + i];
            out.push((
                key,
                Self {
                    buf: self.buf,
                    pos: vec_off + i * bw,
                    parent_width: bw,
                    packed_type: val_pt,
                },
            ));
        }
        Ok(Some(out))
    }

    /// Read all elements if this value is a heterogeneous FlexBuffers vector, or `None` otherwise.
    pub(crate) fn vec_entries(&self) -> Result<Option<Vec<Self>>, FbError> {
        if self.ftype() != FBT_VECTOR {
            return Ok(None);
        }
        let vec_off = self.follow_indirect()?;
        let bw = self.elem_width();
        let len_pos = vec_off
            .checked_sub(bw)
            .ok_or_else(|| FbError::new("FlexBuffers vector header out of bounds"))?;
        let vlen = flex_read_uint(self.buf, len_pos, bw)?;
        let vals_bytes = vlen
            .checked_mul(bw)
            .ok_or_else(|| FbError::new("FlexBuffers vector length overflow"))?;
        let types_off = vec_off
            .checked_add(vals_bytes)
            .ok_or_else(|| FbError::new("FlexBuffers vector types offset overflow"))?;
        if types_off
            .checked_add(vlen)
            .is_none_or(|end| end > self.buf.len())
        {
            return Err(FbError::new("FlexBuffers vector types out of bounds"));
        }
        let mut out = Vec::with_capacity(vlen);
        for i in 0..vlen {
            out.push(Self {
                buf: self.buf,
                pos: vec_off + i * bw,
                parent_width: bw,
                packed_type: self.buf[types_off + i],
            });
        }
        Ok(Some(out))
    }
}

/// Minimal FlexBuffers encoder for tests and fixtures (all widths 4 bytes), able to express
/// hostile layouts such as aliased key pointers that real encoders never produce.
#[cfg(any(test, feature = "__fixtures"))]
pub(crate) mod flex_test {
    /// Packed type of a 4-byte-wide indirect map child.
    pub(crate) const MAP: u8 = (super::FBT_MAP << 2) | 2;
    /// Packed type of a string whose length prefix is 4 bytes.
    pub(crate) const STRING: u8 = (super::FBT_STRING << 2) | 2;
    /// Packed type of `Null`.
    pub(crate) const NULL: u8 = super::FBT_NULL << 2;

    #[derive(Default)]
    pub(crate) struct Flex {
        pub(crate) buf: Vec<u8>,
    }

    impl Flex {
        fn u32(&mut self, v: usize) {
            assert!(
                v <= u32::MAX as usize,
                "FlexBuffers fixture offset overflow"
            );
            self.buf.extend_from_slice(&(v as u32).to_le_bytes());
        }

        /// Append a NUL-terminated key; returns its start offset.
        pub(crate) fn key(&mut self, s: &str) -> usize {
            let p = self.buf.len();
            self.buf.extend_from_slice(s.as_bytes());
            self.buf.push(0);
            p
        }

        /// Append a length-prefixed string; returns its payload offset.
        pub(crate) fn string(&mut self, s: &str) -> usize {
            self.u32(s.len());
            self.key(s)
        }

        /// Append a map of `(key_offset, packed_type, target_offset)`; returns its vector offset.
        /// Keys are written in the order given (callers keep them sorted for honest maps).
        pub(crate) fn map(&mut self, entries: &[(usize, u8, usize)]) -> usize {
            self.u32(entries.len());
            let keys_off = self.buf.len();
            for &(k, _, _) in entries {
                let p = self.buf.len();
                self.u32(p - k);
            }
            let p = self.buf.len();
            self.u32(p - keys_off);
            self.u32(4);
            self.u32(entries.len());
            let vec_off = self.buf.len();
            for &(_, ty, target) in entries {
                let p = self.buf.len();
                self.u32(if ty == NULL { 0 } else { p - target });
            }
            for &(_, ty, _) in entries {
                self.buf.push(ty);
            }
            vec_off
        }

        /// Finish with a root map at `root`.
        pub(crate) fn finish(mut self, root: usize) -> Vec<u8> {
            let p = self.buf.len();
            self.u32(p - root);
            self.buf.push(MAP);
            self.buf.push(4);
            self.buf
        }
    }
}

#[cfg(test)]
mod tests {
    use super::flex_test::{Flex, MAP, STRING};
    use super::*;

    #[test]
    fn table_vectors_check_extent_then_decode_each_offset_lazily() {
        use crate::fixture::{FbBuilder, FbField};
        let mut fb = FbBuilder::new();
        let child = fb.push_table(1, &[(0, FbField::U8(42))]);
        let entries = fb.push_offset_vec(&[child, child, child]);
        let empty = fb.push_offset_vec(&[]);
        let root = fb.push_table(
            2,
            &[(0, FbField::Offset(entries)), (1, FbField::Offset(empty))],
        );
        let mut buf = fb.finish(root);
        let table = FbTable::root(&buf).unwrap();
        assert!(table.get_table_vec_opt(2).unwrap().is_none());
        assert!(table.get_table_vec_opt(1).unwrap().unwrap().is_empty());
        let base = table.get_table_vec(0).unwrap().base;

        // Corrupt only the middle offset. Both neighbors alias the same table.
        buf[base + 4..base + 8].copy_from_slice(&u32::MAX.to_le_bytes());
        let mut tables = FbTable::root(&buf)
            .unwrap()
            .get_table_vec_opt(0)
            .unwrap()
            .unwrap();
        assert_eq!(tables.len(), 3);
        assert_eq!(tables.next().unwrap().unwrap().get_u8(0, 0).unwrap(), 42);
        assert!(tables.next().unwrap().is_err());
        assert_eq!(tables.len(), 1);
        assert_eq!(tables.next().unwrap().unwrap().get_u8(0, 0).unwrap(), 42);
        assert!(tables.next().is_none());

        buf[base - 4..base].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(FbTable::root(&buf).unwrap().get_table_vec_opt(0).is_err());
    }

    #[test]
    fn flex_map_entries_decodes_honest_map_and_memoizes_shared_keys() {
        let mut f = Flex::default();
        let k = f.key("url_prefix");
        let s = f.string("s3://a/");
        let inner_a = f.map(&[(k, STRING, s)]);
        let inner_b = f.map(&[(k, STRING, s)]); // shares the key string, like real encoders
        let ka = f.key("a");
        let kb = f.key("b");
        let root = f.map(&[(ka, MAP, inner_a), (kb, MAP, inner_b)]);
        let buf = f.finish(root);

        let mut scan = FlexKeyScan::new(&buf);
        let entries = FlexRef::root(&buf)
            .unwrap()
            .map_entries(&mut scan)
            .unwrap()
            .unwrap();
        assert_eq!(entries.iter().map(|e| e.0).collect::<Vec<_>>(), ["a", "b"]);
        for (_, v) in entries {
            let fields = v.map_entries(&mut scan).unwrap().unwrap();
            assert_eq!(fields[0].0, "url_prefix");
            assert_eq!(fields[0].1.as_str().unwrap(), Some("s3://a/"));
        }
    }

    /// zarr-virtual#51: many entries pointing into one long, late-terminated key used to cost
    /// `entries * key_len` byte scans. The shared budget must refuse it after O(buf.len()) work.
    #[test]
    fn flex_map_entries_rejects_aliased_overlapping_keys_in_linear_time() {
        const KEY_LEN: usize = 1 << 20;
        const ENTRIES: usize = 1 << 16;
        let mut f = Flex::default();
        let long = f.key(&"a".repeat(KEY_LEN));
        let entries: Vec<_> = (0..ENTRIES)
            .map(|i| (long + i, super::flex_test::NULL, 0))
            .collect();
        let root = f.map(&entries);
        let buf = f.finish(root);

        let start = std::time::Instant::now();
        let err = FlexRef::root(&buf)
            .unwrap()
            .map_entries(&mut FlexKeyScan::new(&buf))
            .expect_err("overlapping aliased keys must exhaust the scan budget");
        assert!(err.into_detail().contains("scan budget"));
        // Unbounded, this is ~6.9e10 byte comparisons; bounded, it is ~1.3e6.
        assert!(
            start.elapsed() < std::time::Duration::from_secs(5),
            "key scanning is not linear: {:?}",
            start.elapsed()
        );
    }

    /// Aliasing one map from many parents must not multiply work past the shared budget either.
    #[test]
    fn flex_shared_scan_budget_bounds_repeatedly_aliased_maps() {
        let mut f = Flex::default();
        let k = f.key("k");
        let inner = f.map(&vec![(k, super::flex_test::NULL, 0); 64]);
        let ka = f.key("a");
        let root = f.map(&vec![(ka, MAP, inner); 4096]);
        let buf = f.finish(root);

        let mut scan = FlexKeyScan::new(&buf);
        let parents = FlexRef::root(&buf)
            .unwrap()
            .map_entries(&mut scan)
            .unwrap()
            .unwrap();
        let err = parents
            .iter()
            .try_for_each(|(_, v)| v.map_entries(&mut scan).map(drop))
            .expect_err("re-walking one aliased map thousands of times must exhaust the budget");
        assert!(err.into_detail().contains("scan budget"));
    }
}
