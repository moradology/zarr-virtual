//! Overflow-checked memory accounting for parsed metadata structures.

use std::mem::size_of;

use serde_json::Value;

use crate::error::Error;
use crate::hierarchy::ZarrNode;
use crate::meta::{ArrayMeta, CodecSpec, GroupMeta};

/// Conservative per-entry node overhead for `BTreeMap` / `BTreeSet`.
pub(crate) const BTREE_ENTRY_OVERHEAD: usize = 24;
/// Conservative per-slot overhead for `HashMap` control bytes and load factor.
#[cfg(any(feature = "icechunk", feature = "kerchunk"))]
pub(crate) const HASHMAP_ENTRY_OVERHEAD: usize = 8;

/// Running checked byte counter with an optional hard ceiling.
#[derive(Debug, Clone)]
pub(crate) struct ParsedBudget {
    what: &'static str,
    used: usize,
    cap: Option<usize>,
}

impl ParsedBudget {
    pub(crate) fn new(what: &'static str, cap: Option<usize>) -> Self {
        Self {
            what,
            used: 0,
            cap,
        }
    }

    #[cfg(any(feature = "icechunk", feature = "kerchunk"))]
    #[inline]
    pub(crate) fn used(&self) -> usize {
        self.used
    }

    fn overflow_err(&self) -> Error {
        Error::limit(
            self.what,
            u64::MAX,
            u64::try_from(self.cap.unwrap_or(usize::MAX)).unwrap_or(u64::MAX),
        )
    }

    /// Charge `bytes` using checked arithmetic, failing before allocation if `cap` would be
    /// exceeded.
    pub(crate) fn try_charge(&mut self, bytes: usize) -> Result<(), Error> {
        let next = self
            .used
            .checked_add(bytes)
            .ok_or_else(|| self.overflow_err())?;
        if let Some(cap) = self.cap
            && next > cap
        {
            return Err(Error::limit(
                self.what,
                u64::try_from(next).unwrap_or(u64::MAX),
                u64::try_from(cap).unwrap_or(u64::MAX),
            ));
        }
        self.used = next;
        Ok(())
    }

    /// Charge `count * elem_size` using checked arithmetic.
    #[cfg(feature = "icechunk")]
    pub(crate) fn try_charge_mul(&mut self, count: usize, elem_size: usize) -> Result<(), Error> {
        let total = count
            .checked_mul(elem_size)
            .ok_or_else(|| self.overflow_err())?;
        self.try_charge(total)
    }

    /// Charge `opt` bytes, treating `None` as an arithmetic overflow.
    pub(crate) fn try_charge_opt(&mut self, bytes: Option<usize>) -> Result<(), Error> {
        let bytes = bytes.ok_or_else(|| self.overflow_err())?;
        self.try_charge(bytes)
    }
}

/// Heap bytes of one `Arc<str>` allocation (two refcount words plus UTF-8 bytes).
#[cfg(any(feature = "icechunk", feature = "kerchunk"))]
pub(crate) fn arc_str_bytes(s: &str) -> Option<usize> {
    size_of::<usize>().checked_mul(2)?.checked_add(s.len())
}

/// Heap bytes of a `HashMap<K, V>` backing table for `capacity` entries.
#[cfg(any(feature = "icechunk", feature = "kerchunk"))]
pub(crate) fn hashmap_table_bytes<K, V>(capacity: usize) -> Option<usize> {
    let slot = size_of::<(K, V)>().checked_add(HASHMAP_ENTRY_OVERHEAD)?;
    capacity.checked_mul(slot)
}

/// Heap bytes of a `Vec<T>` backing buffer for `capacity` elements.
#[cfg(feature = "icechunk")]
pub(crate) fn vec_table_bytes<T>(capacity: usize) -> Option<usize> {
    capacity.checked_mul(size_of::<T>())
}

/// Heap bytes owned by a `serde_json::Value` (excluding `size_of::<Value>()` itself).
pub(crate) fn value_heap_bytes(root: &Value) -> Option<usize> {
    let mut total = 0usize;
    let mut stack = vec![root];
    while let Some(val) = stack.pop() {
        match val {
            Value::Null | Value::Bool(_) | Value::Number(_) => {}
            Value::String(s) => {
                total = total.checked_add(s.capacity())?;
            }
            Value::Array(arr) => {
                let buf = arr.capacity().checked_mul(size_of::<Value>())?;
                total = total.checked_add(buf)?;
                stack.extend(arr.iter());
            }
            Value::Object(map) => {
                let entry_fixed = size_of::<(String, Value)>().checked_add(BTREE_ENTRY_OVERHEAD)?;
                for (k, v) in map {
                    total = total
                        .checked_add(entry_fixed)?
                        .checked_add(k.capacity())?;
                    stack.push(v);
                }
            }
        }
    }
    Some(total)
}

/// Heap bytes owned by a `BTreeMap<String, Value>` (excluding the map struct itself).
pub(crate) fn attr_map_heap_bytes(map: &std::collections::BTreeMap<String, Value>) -> Option<usize> {
    let entry_fixed = size_of::<(String, Value)>().checked_add(BTREE_ENTRY_OVERHEAD)?;
    let mut total = 0usize;
    for (k, v) in map {
        total = total
            .checked_add(entry_fixed)?
            .checked_add(k.capacity())?
            .checked_add(value_heap_bytes(v)?)?;
    }
    Some(total)
}

/// Heap bytes owned by a [`CodecSpec`] (excluding `size_of::<CodecSpec>()` itself).
pub(crate) fn codec_spec_heap_bytes(spec: &CodecSpec) -> Option<usize> {
    spec.name
        .capacity()
        .checked_add(value_heap_bytes(&spec.configuration)?)
}

/// Heap bytes owned by a [`GroupMeta`] (excluding `size_of::<GroupMeta>()` itself).
pub(crate) fn group_meta_heap_bytes(meta: &GroupMeta) -> Option<usize> {
    attr_map_heap_bytes(&meta.attributes)
}

/// Heap bytes owned by an [`ArrayMeta`] (excluding `size_of::<ArrayMeta>()` itself).
pub(crate) fn array_meta_heap_bytes(meta: &ArrayMeta) -> Option<usize> {
    let mut total = meta.shape.capacity().checked_mul(size_of::<u64>())?;
    total = total.checked_add(meta.chunk_shape.capacity().checked_mul(size_of::<u64>())?)?;
    total = total.checked_add(meta.data_type.capacity())?;
    if let Some(cfg) = &meta.data_type_configuration {
        total = total.checked_add(value_heap_bytes(cfg)?)?;
    }
    if let Some(fv) = &meta.fill_value {
        total = total.checked_add(value_heap_bytes(fv)?)?;
    }
    total = total.checked_add(meta.codecs.capacity().checked_mul(size_of::<CodecSpec>())?)?;
    for c in &meta.codecs {
        total = total.checked_add(codec_spec_heap_bytes(c)?)?;
    }
    if let Some(dims) = &meta.dimension_names {
        total = total.checked_add(dims.capacity().checked_mul(size_of::<Option<String>>())?)?;
        for d in dims.iter().flatten() {
            total = total.checked_add(d.capacity())?;
        }
    }
    total = total.checked_add(attr_map_heap_bytes(&meta.attributes)?)?;
    Some(total)
}

/// Heap bytes owned by a [`ZarrNode`] (excluding `size_of::<ZarrNode>()` itself).
pub(crate) fn zarr_node_heap_bytes(node: &ZarrNode) -> Option<usize> {
    match node {
        ZarrNode::Group(g) => group_meta_heap_bytes(g),
        ZarrNode::Array(a) => array_meta_heap_bytes(a),
    }
}

/// Heap bytes of one `(String, ZarrNode)` entry in a `BTreeMap<String, ZarrNode>`.
pub(crate) fn hierarchy_node_entry_bytes(path_cap: usize, node: &ZarrNode) -> Option<usize> {
    size_of::<(String, ZarrNode)>()
        .checked_add(BTREE_ENTRY_OVERHEAD)?
        .checked_add(path_cap)?
        .checked_add(zarr_node_heap_bytes(node)?)
}
