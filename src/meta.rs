//! Minimal Zarr v2/v3 node metadata: enough to describe the arrays and groups a virtual store
//! exposes, without any decoding machinery.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::error::{Error, ErrorKind};
use crate::hierarchy::unsupported_version;

/// Which revision of the Zarr specification a node was written to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZarrVersion {
    /// Zarr format 2 (`.zarray` / `.zgroup` / `.zattrs`).
    V2,
    /// Zarr format 3 (`zarr.json`).
    V3,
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
        let join = |sep: char| {
            index
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(&sep.to_string())
        };
        match *self {
            Self::Default { separator } => {
                if index.is_empty() {
                    "c".to_string()
                } else {
                    format!("c{separator}{}", join(separator))
                }
            }
            Self::V2 { separator } => {
                if index.is_empty() {
                    "0".to_string()
                } else {
                    join(separator)
                }
            }
        }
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
    /// Raw `fill_value`; `None` when absent or `null`.
    pub fill_value: Option<Value>,
    /// Codec chain (v3 `codecs`, or v2 `filters` followed by `compressor`).
    pub codecs: Vec<CodecSpec>,
    /// Chunk key encoding.
    pub chunk_key: ChunkKeyEncoding,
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
        Self::from_v3_value(&serde_json::from_slice(bytes)?)
    }

    /// Parse an already-decoded Zarr v3 array document.
    pub fn from_v3_value(val: &Value) -> Result<Self, Error> {
        check_zarr_format(val, 3)?;
        if let Some(nt) = val.get("node_type") {
            match nt.as_str() {
                Some("array") => {}
                Some(other) => {
                    return Err(bad(
                        "node_type",
                        format!("expected \"array\", got {other:?}"),
                    ));
                }
                None => return Err(bad("node_type", format!("expected \"array\", got {nt}"))),
            }
        }
        let shape = u64_vec(val.get("shape").ok_or_else(|| missing("shape"))?, "shape")?;
        let data_type = match val.get("data_type") {
            Some(Value::String(s)) => s.clone(),
            Some(other @ Value::Object(_)) => other
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| bad("data_type", "extension data type is missing \"name\""))?
                .to_string(),
            _ => return Err(missing("data_type")),
        };
        let grid = val.get("chunk_grid").ok_or_else(|| missing("chunk_grid"))?;
        let grid_name = grid.get("name").and_then(Value::as_str).unwrap_or("");
        if grid_name != "regular" {
            return Err(unsupported(
                "chunk_grid",
                format!("only the regular chunk grid is supported, got {grid_name:?}"),
            ));
        }
        let chunk_shape = positive_u64_vec(
            grid.get("configuration")
                .and_then(|c| c.get("chunk_shape"))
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
        let chunk_key = match val.get("chunk_key_encoding") {
            None | Some(Value::Null) => ChunkKeyEncoding::Default { separator: '/' },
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
                    format!("expected an object, got {other}"),
                ));
            }
        };
        let codecs = match val.get("codecs") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(a)) => a.iter().map(codec_from_v3).collect::<Result<_, _>>()?,
            Some(_) => return Err(bad("codecs", "expected an array")),
        };
        let dimension_names = match val.get("dimension_names") {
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
                Some(
                    a.iter()
                        .map(|n| match n {
                            Value::Null => Ok(None),
                            Value::String(s) => Ok(Some(s.clone())),
                            other => Err(bad(
                                "dimension_names",
                                format!("expected string or null, got {other}"),
                            )),
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                )
            }
            Some(_) => return Err(bad("dimension_names", "expected an array")),
        };
        Ok(Self {
            version: ZarrVersion::V3,
            shape,
            chunk_shape,
            data_type,
            fill_value: val.get("fill_value").filter(|v| !v.is_null()).cloned(),
            codecs,
            chunk_key,
            dimension_names,
            attributes: parse_v3_attributes(val)?,
        })
    }

    /// Parse a Zarr v2 `.zarray` document with optional `.zattrs` bytes.
    pub fn from_v2(zarray: &[u8], zattrs: Option<&[u8]>) -> Result<Self, Error> {
        let zarray: Value = serde_json::from_slice(zarray)?;
        let zattrs: Option<Value> = zattrs.map(serde_json::from_slice).transpose()?;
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
            fill_value: zarray.get("fill_value").filter(|v| !v.is_null()).cloned(),
            codecs,
            chunk_key: ChunkKeyEncoding::V2 { separator: sep },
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
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [0, 3]}}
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
}
