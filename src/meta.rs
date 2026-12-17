//! Minimal Zarr v2/v3 node metadata: enough to describe the arrays and groups a virtual store
//! exposes, without any decoding machinery.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::error::{Error, ErrorKind};
use crate::hierarchy::unsupported_version;

/// Which revision of the Zarr specification a node was written to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum ZarrVersion {
    /// Zarr format 2 (`.zarray` / `.zgroup` / `.zattrs`).
    V2,
    /// Zarr format 3 (`zarr.json`).
    V3,
}

/// Zarr v2 in-chunk memory layout (the `.zarray` `order` field).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArrayOrder {
    /// Row-major (`"C"`): last dimension varies fastest.
    C,
    /// Column-major (`"F"`): first dimension varies fastest.
    F,
}

/// One entry of a Zarr v2/v3 codec or filter chain, preserving its name and raw JSON
/// configuration.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CodecSpec {
    /// Codec identifier (`"bytes"`, `"zstd"`, `"blosc"`, …).
    pub name: String,
    /// Raw codec configuration (`Value::Null` when absent).
    pub configuration: Value,
}

/// How chunk indices map to store keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ChunkKeyEncoding {
    /// v3 `default` encoding: `c<sep>i<sep>j` (separator `/` unless configured as `.`).
    Default {
        /// Separator between the `c` prefix and indices.
        separator: char,
    },
    /// v2 encoding: `i<sep>j` (separator `.` unless configured as `/`).
    V2 {
        /// Separator between indices.
        separator: char,
    },
}

impl ChunkKeyEncoding {
    /// Store key (relative to the array path) for chunk `index`.
    pub fn key(&self, index: &[u64]) -> String {
        self.key_at("", index.iter().copied())
    }

    pub(crate) fn key_at(&self, path: &str, index: impl ExactSizeIterator<Item = u64>) -> String {
        use std::fmt::Write;

        let separator = match *self {
            Self::Default { separator } | Self::V2 { separator } => separator,
        };
        // Reserve space for the path, optional "c", separators and up to 20 digits per axis.
        let mut key =
            String::with_capacity(path.len() + 2 + index.len() * (20 + separator.len_utf8()));
        if !path.is_empty() {
            key.push_str(path);
            key.push('/');
        }
        let default = matches!(self, Self::Default { .. });
        if default {
            key.push('c');
        } else if index.len() == 0 {
            key.push('0');
        }
        for (axis, coord) in index.enumerate() {
            if default || axis != 0 {
                key.push(separator);
            }
            // Formatting a u64 into a String is infallible.
            let _ = write!(key, "{coord}");
        }
        key
    }
}

/// Group metadata (attributes attached to a Zarr group node).
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct GroupMeta {
    /// Group attributes (`.zattrs` in v2, `attributes` in v3).
    pub attributes: BTreeMap<String, Value>,
}

impl GroupMeta {
    pub(crate) fn new(attributes: BTreeMap<String, Value>) -> Self {
        Self { attributes }
    }
}

/// Array metadata for either Zarr specification version.
///
/// Data types, fill values, and codec configurations are kept as raw JSON-derived values: this
/// crate resolves *where* chunk bytes live, and leaves decoding to the caller. `serde_json` is
/// therefore part of the public API (it follows 1.x semver).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ArrayMeta {
    /// Specification version the metadata was written to.
    pub version: ZarrVersion,
    /// Array shape, slowest-varying dimension first.
    pub shape: Vec<u64>,
    /// Regular chunk shape, same order as [`Self::shape`].
    pub chunk_shape: Vec<u64>,
    /// v3 `data_type` or the v2 `dtype` string (e.g. `"float32"`, `"<f4"`).
    pub data_type: String,
    /// Raw `configuration` object for a Zarr v3 object-form extension `data_type`, or `None` for
    /// string `data_type` / Zarr v2 `dtype` / extensions without configuration.
    pub data_type_configuration: Option<Value>,
    /// Raw `fill_value`; `None` when absent or `null`.
    pub fill_value: Option<Value>,
    /// Codec chain (v3 `codecs`, or v2 `filters` followed by `compressor`).
    pub codecs: Vec<CodecSpec>,
    /// Chunk key encoding.
    pub chunk_key: ChunkKeyEncoding,
    /// Zarr v2 `order` (`"C"` or `"F"`); `None` for v3 arrays (which express layout via the
    /// `transpose` codec in [`Self::codecs`]) or v2 documents that omit the field.
    pub order: Option<ArrayOrder>,
    /// v3 `dimension_names`, or the `_ARRAY_DIMENSIONS` attribute xarray writes in v2.
    pub dimension_names: Option<Vec<Option<String>>>,
    /// Array attributes (`.zattrs` in v2, `attributes` in v3).
    pub attributes: BTreeMap<String, Value>,
}

fn bad(field: &'static str, detail: impl Into<String>) -> Error {
    Error::invalid_metadata(format!("field {field}: {}", detail.into()))
}

fn missing(field: &'static str) -> Error {
    Error::invalid_metadata(format!("required field {field} is missing"))
}

fn unsupported(feature: &str, detail: String) -> Error {
    Error::new(
        ErrorKind::Unsupported,
        format!("unsupported {feature}: {detail}"),
    )
}

pub(crate) fn parse_v3_attributes(val: &Value) -> Result<BTreeMap<String, Value>, Error> {
    match val.get("attributes") {
        None | Some(Value::Null) => Ok(BTreeMap::new()),
        Some(Value::Object(m)) => Ok(m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
        Some(other) => Err(bad(
            "attributes",
            format!("expected a JSON object or null, got {other}"),
        )),
    }
}

pub(crate) fn parse_v2_zattrs(zattrs: Option<&Value>) -> Result<BTreeMap<String, Value>, Error> {
    match zattrs {
        None => Ok(BTreeMap::new()),
        Some(Value::Object(m)) => Ok(m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
        Some(other) => Err(Error::invalid_metadata(format!(
            ".zattrs must be a JSON object, got {other}"
        ))),
    }
}

fn validate_u64_slice<'a>(v: &'a Value, field: &'static str) -> Result<&'a [Value], Error> {
    let arr = v
        .as_array()
        .ok_or_else(|| bad(field, "expected an array of non-negative integers"))?;
    for x in arr {
        if x.as_u64().is_none() {
            return Err(bad(
                field,
                format!("expected non-negative integer, got {x}"),
            ));
        }
    }
    Ok(arr.as_slice())
}

fn validate_positive_u64_slice<'a>(
    v: &'a Value,
    field: &'static str,
) -> Result<&'a [Value], Error> {
    let arr = validate_u64_slice(v, field)?;
    if arr.iter().any(|x| x.as_u64() == Some(0)) {
        return Err(bad(
            field,
            "chunk dimensions must be positive integers (>= 1)",
        ));
    }
    Ok(arr)
}

fn u64_vec(v: &Value, field: &'static str) -> Result<Vec<u64>, Error> {
    v.as_array()
        .ok_or_else(|| bad(field, "expected an array of non-negative integers"))?
        .iter()
        .map(|x| {
            x.as_u64()
                .ok_or_else(|| bad(field, format!("expected non-negative integer, got {x}")))
        })
        .collect()
}

fn positive_u64_vec(v: &Value, field: &'static str) -> Result<Vec<u64>, Error> {
    let dims = u64_vec(v, field)?;
    if dims.contains(&0) {
        return Err(bad(
            field,
            "chunk dimensions must be positive integers (>= 1)",
        ));
    }
    Ok(dims)
}

pub(crate) const V3_ARRAY_KNOWN_FIELDS: &[&str] = &[
    "zarr_format",
    "node_type",
    "shape",
    "data_type",
    "chunk_grid",
    "chunk_key_encoding",
    "fill_value",
    "codecs",
    "attributes",
    "storage_transformers",
    "dimension_names",
];

pub(crate) const V3_GROUP_KNOWN_FIELDS: &[&str] = &[
    "zarr_format",
    "node_type",
    "attributes",
    "consolidated_metadata",
];

pub(crate) fn check_v3_unknown_extensions(
    obj: &serde_json::Map<String, Value>,
    known_fields: &[&str],
) -> Result<(), Error> {
    for (key, val) in obj {
        if known_fields.contains(&key.as_str()) {
            continue;
        }
        match val.as_object() {
            Some(ext) => match ext.get("must_understand") {
                Some(Value::Bool(false)) => {}
                Some(Value::Bool(true)) | None => {
                    return Err(unsupported(
                        "extension",
                        format!("unknown mandatory Zarr v3 extension {key:?}"),
                    ));
                }
                Some(other) => {
                    return Err(bad(
                        "must_understand",
                        format!("extension {key:?} must_understand must be a boolean, got {other}"),
                    ));
                }
            },
            None => {
                return Err(unsupported(
                    "extension",
                    format!("unknown Zarr v3 extension {key:?}"),
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn check_v3_group_extensions(val: &Value) -> Result<(), Error> {
    if let Some(obj) = val.as_object() {
        check_v3_unknown_extensions(obj, V3_GROUP_KNOWN_FIELDS)?;
    }
    Ok(())
}

/// Borrowed structural representation of a validated Zarr v3 array `zarr.json` document.
pub(crate) struct V3Structure<'a> {
    pub(crate) shape: &'a [Value],
    pub(crate) chunk_shape: &'a [Value],
    pub(crate) data_type_name: &'a str,
    pub(crate) data_type_configuration: Option<&'a Value>,
    pub(crate) fill_value: &'a Value,
    pub(crate) chunk_key: ChunkKeyEncoding,
    pub(crate) codecs: &'a [Value],
    pub(crate) dimension_names: Option<&'a [Value]>,
    pub(crate) attributes: Option<&'a serde_json::Map<String, Value>>,
}

fn validate_v3_codec(entry: &Value) -> Result<(), Error> {
    match entry {
        Value::String(name) => {
            if name.is_empty() {
                return Err(bad("codecs", "codec name must not be empty"));
            }
            Ok(())
        }
        Value::Object(obj) => {
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| bad("codecs", "codec entry is missing a string \"name\""))?;
            let _ = name;
            match obj.get("configuration") {
                None | Some(Value::Null) | Some(Value::Object(_)) => Ok(()),
                Some(other) => Err(bad(
                    "codecs",
                    format!("codec configuration must be an object, got {other}"),
                )),
            }
        }
        other => Err(bad("codecs", format!("unexpected codec entry {other}"))),
    }
}

/// Parse and structurally validate a Zarr v3 array `zarr.json` document without allocating.
pub(crate) fn parse_v3_structure(value: &Value) -> Result<V3Structure<'_>, Error> {
    let Some(obj) = value.as_object() else {
        return Err(Error::invalid_metadata(format!(
            "Zarr metadata document must be a JSON object, got {value}"
        )));
    };
    match obj.get("zarr_format") {
        None => return Err(missing("zarr_format")),
        Some(v) => match v.as_u64() {
            Some(3) => {}
            Some(other) => return Err(unsupported_version(other)),
            None => {
                return Err(bad("zarr_format", format!("expected integer 3, got {v}")));
            }
        },
    }
    match obj.get("node_type") {
        None => return Err(missing("node_type")),
        Some(nt) => match nt.as_str() {
            Some("array") => {}
            Some(other) => {
                return Err(bad(
                    "node_type",
                    format!("expected \"array\", got {other:?}"),
                ));
            }
            None => return Err(bad("node_type", format!("expected \"array\", got {nt}"))),
        },
    }
    check_v3_unknown_extensions(obj, V3_ARRAY_KNOWN_FIELDS)?;
    match obj.get("storage_transformers") {
        None | Some(Value::Null) => {}
        Some(Value::Array(arr)) if arr.is_empty() => {}
        Some(Value::Array(arr)) => {
            return Err(unsupported(
                "storage_transformers",
                format!(
                    "non-empty storage_transformers ({} entries) are not supported",
                    arr.len()
                ),
            ));
        }
        Some(other) => {
            return Err(bad(
                "storage_transformers",
                format!("expected an array, got {other}"),
            ));
        }
    }
    let shape = validate_u64_slice(obj.get("shape").ok_or_else(|| missing("shape"))?, "shape")?;
    let (data_type_name, data_type_configuration) = match obj.get("data_type") {
        None => return Err(missing("data_type")),
        Some(Value::String(s)) => {
            if s.is_empty() {
                return Err(bad("data_type", "data_type name must not be empty"));
            }
            (s.as_str(), None)
        }
        Some(Value::Object(dt_obj)) => {
            let name = dt_obj
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| bad("data_type", "extension data type is missing \"name\""))?;
            let config = match dt_obj.get("configuration") {
                None => None,
                Some(cfg @ Value::Object(_)) => Some(cfg),
                Some(other) => {
                    return Err(bad(
                        "data_type",
                        format!("extension data type configuration must be an object, got {other}"),
                    ));
                }
            };
            (name, config)
        }
        Some(other) => {
            return Err(bad(
                "data_type",
                format!("expected a string or extension object, got {other}"),
            ));
        }
    };
    let grid = obj.get("chunk_grid").ok_or_else(|| missing("chunk_grid"))?;
    let grid_obj = grid
        .as_object()
        .ok_or_else(|| bad("chunk_grid", format!("expected an object, got {grid}")))?;
    let grid_name = grid_obj
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| bad("chunk_grid", "expected a string \"name\""))?;
    if grid_name != "regular" {
        return Err(unsupported(
            "chunk_grid",
            format!("only the regular chunk grid is supported, got {grid_name:?}"),
        ));
    }
    let grid_cfg = grid_obj
        .get("configuration")
        .ok_or_else(|| missing("chunk_grid.configuration.chunk_shape"))?;
    let grid_cfg_obj = grid_cfg.as_object().ok_or_else(|| {
        bad(
            "chunk_grid",
            format!("configuration must be an object, got {grid_cfg}"),
        )
    })?;
    let chunk_shape = validate_positive_u64_slice(
        grid_cfg_obj
            .get("chunk_shape")
            .ok_or_else(|| missing("chunk_grid.configuration.chunk_shape"))?,
        "chunk_grid",
    )?;
    if chunk_shape.len() != shape.len() {
        return Err(bad(
            "chunk_grid",
            format!(
                "chunk_shape rank {} does not match shape rank {}",
                chunk_shape.len(),
                shape.len()
            ),
        ));
    }
    let chunk_key = match obj.get("chunk_key_encoding") {
        None | Some(Value::Null) => ChunkKeyEncoding::Default { separator: '/' },
        Some(Value::String(name)) => match name.as_str() {
            "default" => ChunkKeyEncoding::Default { separator: '/' },
            "v2" => ChunkKeyEncoding::V2 { separator: '.' },
            other => {
                return Err(unsupported(
                    "chunk_key_encoding",
                    format!("unknown encoding {other:?}"),
                ));
            }
        },
        Some(Value::Object(enc)) => {
            let name = enc.get("name").and_then(Value::as_str).ok_or_else(|| {
                bad(
                    "chunk_key_encoding",
                    "expected an object with string \"name\"",
                )
            })?;
            match name {
                "default" => ChunkKeyEncoding::Default {
                    separator: separator(enc.get("configuration"), '/')?,
                },
                "v2" => ChunkKeyEncoding::V2 {
                    separator: separator(enc.get("configuration"), '.')?,
                },
                other => {
                    return Err(unsupported(
                        "chunk_key_encoding",
                        format!("unknown encoding {other:?}"),
                    ));
                }
            }
        }
        Some(other) => {
            return Err(bad(
                "chunk_key_encoding",
                format!("expected an object or string, got {other}"),
            ));
        }
    };
    let fill_value = obj.get("fill_value").ok_or_else(|| missing("fill_value"))?;
    let codecs = match obj.get("codecs") {
        None | Some(Value::Null) => &[][..],
        Some(Value::Array(a)) => {
            for entry in a {
                validate_v3_codec(entry)?;
            }
            a.as_slice()
        }
        Some(_) => return Err(bad("codecs", "expected an array")),
    };
    let dimension_names = match obj.get("dimension_names") {
        None | Some(Value::Null) => None,
        Some(Value::Array(a)) => {
            if a.len() != shape.len() {
                return Err(bad(
                    "dimension_names",
                    format!(
                        "dimension_names rank {} does not match shape rank {}",
                        a.len(),
                        shape.len()
                    ),
                ));
            }
            for n in a {
                if !matches!(n, Value::Null | Value::String(_)) {
                    return Err(bad(
                        "dimension_names",
                        format!("expected string or null, got {n}"),
                    ));
                }
            }
            Some(a.as_slice())
        }
        Some(_) => return Err(bad("dimension_names", "expected an array")),
    };
    let attributes = match obj.get("attributes") {
        None | Some(Value::Null) => None,
        Some(Value::Object(m)) => Some(m),
        Some(other) => {
            return Err(bad(
                "attributes",
                format!("expected a JSON object or null, got {other}"),
            ));
        }
    };
    Ok(V3Structure {
        shape,
        chunk_shape,
        data_type_name,
        data_type_configuration,
        fill_value,
        chunk_key,
        codecs,
        dimension_names,
        attributes,
    })
}

/// Structurally validate a decoded Zarr v3 array `zarr.json` document.
///
/// Validates `zarr_format` (`3`), `node_type` (`"array"`), required `fill_value` presence (distinct
/// from JSON `null`), `shape` and regular `chunk_grid` structural compatibility, `data_type`
/// (string or extension object), `chunk_key_encoding` (object or shorthand `"default"` / `"v2"`),
/// structural `codecs` declarations, `dimension_names`, `attributes`, rejects non-empty
/// `storage_transformers`, and rejects unknown top-level extensions unless they explicitly declare
/// `"must_understand": false`.
pub fn validate_v3_array(value: &Value) -> Result<(), Error> {
    parse_v3_structure(value).map(|_| ())
}

pub(crate) fn check_zarr_format(val: &Value, expected: u64) -> Result<(), Error> {
    let Some(obj) = val.as_object() else {
        return Err(Error::invalid_metadata(format!(
            "Zarr metadata document must be a JSON object, got {val}"
        )));
    };
    match obj.get("zarr_format") {
        None => Ok(()),
        Some(v) => match v.as_u64() {
            Some(n) if n == expected => Ok(()),
            Some(other) => Err(unsupported_version(other)),
            None => Err(bad(
                "zarr_format",
                format!("expected integer {expected}, got {v}"),
            )),
        },
    }
}

fn separator(cfg: Option<&Value>, default: char) -> Result<char, Error> {
    let obj = match cfg {
        None | Some(Value::Null) => return Ok(default),
        Some(Value::Object(m)) => m,
        Some(other) => {
            return Err(bad(
                "chunk_key_encoding",
                format!("configuration must be an object, got {other}"),
            ));
        }
    };
    match obj.get("separator") {
        None | Some(Value::Null) => Ok(default),
        Some(Value::String(s)) if s == "/" => Ok('/'),
        Some(Value::String(s)) if s == "." => Ok('.'),
        Some(other) => Err(bad(
            "chunk_key_encoding",
            format!("separator must be \"/\" or \".\", got {other}"),
        )),
    }
}

fn codec_from_v3(entry: &Value) -> Result<CodecSpec, Error> {
    match entry {
        Value::String(name) => Ok(CodecSpec {
            name: name.clone(),
            configuration: Value::Null,
        }),
        Value::Object(obj) => Ok(CodecSpec {
            name: obj
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| bad("codecs", "codec entry is missing a string \"name\""))?
                .to_string(),
            configuration: obj.get("configuration").cloned().unwrap_or(Value::Null),
        }),
        other => Err(bad("codecs", format!("unexpected codec entry {other}"))),
    }
}

fn codec_from_v2(entry: &Value, field: &'static str) -> Result<CodecSpec, Error> {
    let obj = entry
        .as_object()
        .ok_or_else(|| bad(field, "codec entry must be an object"))?;
    let name = obj
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| bad(field, "codec entry is missing a string \"id\""))?;
    let cfg: serde_json::Map<String, Value> = obj
        .iter()
        .filter(|(k, _)| k.as_str() != "id")
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    Ok(CodecSpec {
        name: name.to_string(),
        configuration: if cfg.is_empty() {
            Value::Null
        } else {
            Value::Object(cfg)
        },
    })
}

impl ArrayMeta {
    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Parse a Zarr v3 `zarr.json` array document.
    pub fn from_v3(bytes: &[u8]) -> Result<Self, Error> {
        Self::from_v3_value(&crate::json_lenient::from_slice(bytes)?)
    }

    /// Parse an already-decoded Zarr v3 array document.
    pub fn from_v3_value(val: &Value) -> Result<Self, Error> {
        let parsed = parse_v3_structure(val)?;
        let shape = parsed.shape.iter().filter_map(Value::as_u64).collect();
        let chunk_shape = parsed
            .chunk_shape
            .iter()
            .filter_map(Value::as_u64)
            .collect();
        let codecs = parsed
            .codecs
            .iter()
            .map(codec_from_v3)
            .collect::<Result<Vec<_>, _>>()?;
        let dimension_names = parsed
            .dimension_names
            .map(|a| a.iter().map(|n| n.as_str().map(str::to_string)).collect());
        let attributes = parsed
            .attributes
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        Ok(Self {
            version: ZarrVersion::V3,
            shape,
            chunk_shape,
            data_type: parsed.data_type_name.to_string(),
            data_type_configuration: parsed.data_type_configuration.cloned(),
            fill_value: (!parsed.fill_value.is_null()).then(|| parsed.fill_value.clone()),
            codecs,
            chunk_key: parsed.chunk_key,
            order: None,
            dimension_names,
            attributes,
        })
    }

    /// Parse a Zarr v2 `.zarray` document with optional `.zattrs` bytes.
    pub fn from_v2(zarray: &[u8], zattrs: Option<&[u8]>) -> Result<Self, Error> {
        let zarray: Value = crate::json_lenient::from_slice(zarray)?;
        let zattrs: Option<Value> = zattrs.map(crate::json_lenient::from_slice).transpose()?;
        Self::from_v2_value(&zarray, zattrs.as_ref())
    }

    /// Parse already-decoded Zarr v2 `.zarray` / `.zattrs` documents.
    pub fn from_v2_value(zarray: &Value, zattrs: Option<&Value>) -> Result<Self, Error> {
        check_zarr_format(zarray, 2)?;
        let shape = u64_vec(
            zarray.get("shape").ok_or_else(|| missing("shape"))?,
            "shape",
        )?;
        let chunk_shape = positive_u64_vec(
            zarray.get("chunks").ok_or_else(|| missing("chunks"))?,
            "chunks",
        )?;
        if chunk_shape.len() != shape.len() {
            return Err(bad(
                "chunks",
                format!(
                    "chunks rank {} does not match shape rank {}",
                    chunk_shape.len(),
                    shape.len()
                ),
            ));
        }
        let data_type = match zarray.get("dtype") {
            Some(Value::String(s)) => s.clone(),
            Some(other) if !other.is_null() => other.to_string(),
            _ => return Err(missing("dtype")),
        };
        let mut codecs = Vec::new();
        match zarray.get("filters") {
            None | Some(Value::Null) => {}
            Some(Value::Array(filters)) => {
                for f in filters {
                    codecs.push(codec_from_v2(f, "filters")?);
                }
            }
            Some(other) => {
                return Err(bad(
                    "filters",
                    format!("expected an array or null, got {other}"),
                ));
            }
        }
        match zarray.get("compressor") {
            None | Some(Value::Null) => {}
            Some(c) => codecs.push(codec_from_v2(c, "compressor")?),
        }
        let sep = match zarray.get("dimension_separator") {
            None => '.',
            Some(Value::String(s)) if s == "." => '.',
            Some(Value::String(s)) if s == "/" => '/',
            Some(other) => {
                return Err(bad(
                    "dimension_separator",
                    format!("must be \".\" or \"/\", got {other}"),
                ));
            }
        };
        // The v2 spec requires `order`, but like `dimension_separator` this parser tolerates its
        // absence (`None`); any declared value must be exactly "C" or "F".
        let order = match zarray.get("order") {
            None => None,
            Some(Value::String(s)) if s == "C" => Some(ArrayOrder::C),
            Some(Value::String(s)) if s == "F" => Some(ArrayOrder::F),
            Some(other) => {
                return Err(bad("order", format!("must be \"C\" or \"F\", got {other}")));
            }
        };
        let attributes = parse_v2_zattrs(zattrs)?;
        let dimension_names = attributes
            .get("_ARRAY_DIMENSIONS")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|v| v.as_str().map(str::to_string)).collect());
        Ok(Self {
            version: ZarrVersion::V2,
            shape,
            chunk_shape,
            data_type,
            data_type_configuration: None,
            fill_value: zarray.get("fill_value").filter(|v| !v.is_null()).cloned(),
            codecs,
            chunk_key: ChunkKeyEncoding::V2 { separator: sep },
            order,
            dimension_names,
            attributes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_v2_array_with_filters_and_dimensions() {
        let meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[4,4],"chunks":[2,2],"dtype":"<f4","fill_value":"NaN","order":"C","dimension_separator":"/","filters":[{"id":"fletcher32"}],"compressor":{"id":"zlib","level":6}}"#,
            Some(br#"{"_ARRAY_DIMENSIONS":["y","x"],"units":"K"}"#),
        )
        .unwrap();
        assert_eq!(meta.shape, vec![4, 4]);
        assert_eq!(meta.chunk_shape, vec![2, 2]);
        assert_eq!(meta.codecs.len(), 2);
        assert_eq!(meta.codecs[0].name, "fletcher32");
        assert_eq!(meta.codecs[1].configuration["level"], 6);
        assert_eq!(meta.chunk_key.key(&[1, 0]), "1/0");
        assert_eq!(
            meta.dimension_names,
            Some(vec![Some("y".into()), Some("x".into())])
        );
        assert_eq!(meta.attributes["units"], "K");
        assert_eq!(meta.order, Some(ArrayOrder::C));
    }

    #[test]
    fn v2_order_is_preserved_and_validated() {
        let doc = |order: Option<Value>| {
            let mut v = serde_json::json!({
                "zarr_format": 2, "shape": [4, 4], "chunks": [2, 2], "dtype": "<f4"
            });
            if let Some(o) = order {
                v["order"] = o;
            }
            v
        };
        let parse = |order| ArrayMeta::from_v2_value(&doc(order), None);
        assert_eq!(parse(Some("C".into())).unwrap().order, Some(ArrayOrder::C));
        assert_eq!(parse(Some("F".into())).unwrap().order, Some(ArrayOrder::F));
        assert_eq!(parse(None).unwrap().order, None);
        for invalid in [
            serde_json::json!("c"),
            serde_json::json!("f"),
            serde_json::json!("K"),
            serde_json::json!(""),
            serde_json::json!(null),
            serde_json::json!(1),
        ] {
            assert_eq!(
                parse(Some(invalid)).unwrap_err().kind(),
                ErrorKind::InvalidMetadata
            );
        }
    }

    #[test]
    fn parses_v3_array_and_rejects_irregular_grids() {
        let doc = serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [4, 6], "data_type": "int16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 3]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "."}},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, "crc32c"],
            "fill_value": -9, "dimension_names": ["lat", null]
        });
        let meta = ArrayMeta::from_v3_value(&doc).unwrap();
        assert_eq!(meta.chunk_key.key(&[1, 2]), "c.1.2");
        assert_eq!(meta.codecs[1].name, "crc32c");
        assert_eq!(meta.fill_value, Some(serde_json::json!(-9)));
        assert_eq!(meta.dimension_names, Some(vec![Some("lat".into()), None]));
        assert_eq!(meta.order, None);

        let mut rect = doc.clone();
        rect["chunk_grid"] = serde_json::json!({"name": "rectilinear"});
        assert_eq!(
            ArrayMeta::from_v3_value(&rect).unwrap_err().kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            ArrayMeta::from_v3(br#"{"zarr_format":2}"#)
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            ArrayMeta::from_v3(br#"{"zarr_format":3,"shape":[1]}"#)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidMetadata
        );
    }

    #[test]
    fn rejects_zero_chunk_shape_dim_rank_mismatch_and_malformed_fields() {
        // Zero chunk dimension in v3 and v2
        let v3_zero = serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [4, 6], "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [0, 3]}},
            "fill_value": 0.0
        });
        assert_eq!(
            ArrayMeta::from_v3_value(&v3_zero).unwrap_err().kind(),
            ErrorKind::InvalidMetadata
        );
        let v2_zero = serde_json::json!({
            "zarr_format": 2, "shape": [4, 6], "chunks": [2, 0], "dtype": "<f4"
        });
        assert_eq!(
            ArrayMeta::from_v2_value(&v2_zero, None).unwrap_err().kind(),
            ErrorKind::InvalidMetadata
        );

        // v3 dimension_names rank mismatch
        let v3_bad_dims = serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [4, 6], "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 3]}},
            "fill_value": 0.0,
            "dimension_names": ["only_one"]
        });
        assert_eq!(
            ArrayMeta::from_v3_value(&v3_bad_dims).unwrap_err().kind(),
            ErrorKind::InvalidMetadata
        );

        // Non-string dimension_separator and non-array filters in v2
        let v2_bad_sep = serde_json::json!({
            "zarr_format": 2, "shape": [4], "chunks": [2], "dtype": "<f4",
            "dimension_separator": 123
        });
        assert_eq!(
            ArrayMeta::from_v2_value(&v2_bad_sep, None)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidMetadata
        );
        let v2_bad_filters = serde_json::json!({
            "zarr_format": 2, "shape": [4], "chunks": [2], "dtype": "<f4",
            "filters": {"id": "delta"}
        });
        assert_eq!(
            ArrayMeta::from_v2_value(&v2_bad_filters, None)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidMetadata
        );
    }

    fn base_v3_doc() -> Value {
        serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 4],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0.0,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
        })
    }

    #[test]
    fn validate_v3_array_distinguishes_missing_fill_value_from_json_null() {
        let mut missing_fv = base_v3_doc();
        missing_fv.as_object_mut().unwrap().remove("fill_value");
        assert_eq!(
            validate_v3_array(&missing_fv).unwrap_err().kind(),
            ErrorKind::InvalidMetadata
        );

        let mut null_fv = base_v3_doc();
        null_fv["fill_value"] = Value::Null;
        validate_v3_array(&null_fv).expect("JSON null fill_value is structurally valid");
        let meta = ArrayMeta::from_v3_value(&null_fv).unwrap();
        assert_eq!(meta.fill_value, None);
    }

    #[test]
    fn validate_v3_array_storage_transformers_rules() {
        let mut empty_st = base_v3_doc();
        empty_st["storage_transformers"] = serde_json::json!([]);
        validate_v3_array(&empty_st).expect("empty storage_transformers is valid");

        let mut non_empty_st = base_v3_doc();
        non_empty_st["storage_transformers"] =
            serde_json::json!([{"name": "sharding_indexed", "configuration": {}}]);
        assert_eq!(
            validate_v3_array(&non_empty_st).unwrap_err().kind(),
            ErrorKind::Unsupported
        );

        let mut bad_st = base_v3_doc();
        bad_st["storage_transformers"] = serde_json::json!({"name": "bad"});
        assert_eq!(
            validate_v3_array(&bad_st).unwrap_err().kind(),
            ErrorKind::InvalidMetadata
        );
    }

    #[test]
    fn validate_v3_array_unknown_extensions_rules() {
        let mut mandatory = base_v3_doc();
        mandatory["custom_ext"] = serde_json::json!({"must_understand": true, "configuration": {}});
        assert_eq!(
            validate_v3_array(&mandatory).unwrap_err().kind(),
            ErrorKind::Unsupported
        );

        let mut implicit_mandatory = base_v3_doc();
        implicit_mandatory["custom_ext"] = serde_json::json!({"configuration": {}});
        assert_eq!(
            validate_v3_array(&implicit_mandatory).unwrap_err().kind(),
            ErrorKind::Unsupported
        );

        let mut optional = base_v3_doc();
        optional["custom_ext"] = serde_json::json!({"must_understand": false, "configuration": {}});
        validate_v3_array(&optional).expect("optional unknown extension must be allowed");

        let mut bad_flag = base_v3_doc();
        bad_flag["custom_ext"] = serde_json::json!({"must_understand": "false"});
        assert_eq!(
            validate_v3_array(&bad_flag).unwrap_err().kind(),
            ErrorKind::InvalidMetadata
        );
    }

    #[test]
    fn validate_v3_array_shorthand_chunk_key_encoding_and_codecs() {
        let mut def = base_v3_doc();
        def["chunk_key_encoding"] = serde_json::json!("default");
        validate_v3_array(&def).expect("shorthand default is valid");

        let mut v2 = base_v3_doc();
        v2["chunk_key_encoding"] = serde_json::json!("v2");
        validate_v3_array(&v2).expect("shorthand v2 is valid");

        let mut unknown = base_v3_doc();
        unknown["chunk_key_encoding"] = serde_json::json!("custom");
        assert_eq!(
            validate_v3_array(&unknown).unwrap_err().kind(),
            ErrorKind::Unsupported
        );

        let mut bad_codec_cfg = base_v3_doc();
        bad_codec_cfg["codecs"] = serde_json::json!([{"name": "bytes", "configuration": 123}]);
        assert_eq!(
            validate_v3_array(&bad_codec_cfg).unwrap_err().kind(),
            ErrorKind::InvalidMetadata
        );
    }

    #[test]
    fn validate_v3_array_identity_and_extension_data_type() {
        let mut no_ver = base_v3_doc();
        no_ver.as_object_mut().unwrap().remove("zarr_format");
        assert_eq!(
            validate_v3_array(&no_ver).unwrap_err().kind(),
            ErrorKind::InvalidMetadata
        );

        let mut no_nt = base_v3_doc();
        no_nt.as_object_mut().unwrap().remove("node_type");
        assert_eq!(
            validate_v3_array(&no_nt).unwrap_err().kind(),
            ErrorKind::InvalidMetadata
        );

        let mut ext_dt = base_v3_doc();
        ext_dt["data_type"] =
            serde_json::json!({"name": "custom_dtype", "configuration": {"width": 4}});
        validate_v3_array(&ext_dt).expect("valid extension data_type");
        let meta = ArrayMeta::from_v3_value(&ext_dt).unwrap();
        assert_eq!(meta.data_type, "custom_dtype");
        assert_eq!(
            meta.data_type_configuration,
            Some(serde_json::json!({"width": 4}))
        );

        let mut bad_dt_cfg = base_v3_doc();
        bad_dt_cfg["data_type"] = serde_json::json!({"name": "custom_dtype", "configuration": 123});
        assert_eq!(
            validate_v3_array(&bad_dt_cfg).unwrap_err().kind(),
            ErrorKind::InvalidMetadata
        );
    }
}
