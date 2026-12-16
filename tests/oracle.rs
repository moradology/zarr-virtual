//! Differential oracle: compare `zarr-virtual` against fsspec's `ReferenceFileSystem` (Kerchunk)
//! and the official Python `icechunk` package.
//!
//! Ignored by default: it needs fixtures written by `tests/oracle/run.sh` (which pins the
//! reference versions and calls `uv run --with ...`). Run it with
//!
//! ```text
//! tests/oracle/run.sh            # generates fixtures, then runs this test
//! ```
//!
//! With fixtures already generated, run
//! `ZARR_VIRTUAL_ORACLE_DIR=<dir> cargo test --features icechunk-dictionaries --test oracle -- --ignored`.
//! Expectations (the *reference* behaviour) come only from the Python generators;
//! authorization expectations deliberately stay in the recording-mock tests, so the I/O policy
//! used here (local files allowed) can never decide a security result.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::future::{self, Future};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value;
use zarr_virtual::{
    ByteRange, EndpointPolicy, Error, ErrorKind, GetOptions, GetRange, GetResult, IcechunkRef,
    IcechunkStore, KerchunkStore, LocalTargets, MaybeSend, Origin, Store, UndeclaredContainers,
    ZarrNode,
};

/// A read-only filesystem [`Store`] rooted at a directory; external targets are absolute paths
/// or `file://` URIs.
#[derive(Debug)]
struct FsStore {
    root: PathBuf,
}

fn serve(path: &Path, opts: &GetOptions<'_>) -> Result<Option<GetResult>, Error> {
    let data = match fs::read(path) {
        Ok(d) => d,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) if path.is_dir() => {
            let _ = e;
            return Ok(None);
        }
        Err(e) => return Err(Error::backend(path.to_string_lossy(), e)),
    };
    let total = data.len() as u64;
    let (s, e) = match opts.range {
        None => (0, total),
        Some(GetRange::Bounded(r)) if r.end() > total => {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "range past end of object",
            ));
        }
        Some(GetRange::Bounded(r)) => (r.offset(), r.end()),
        Some(GetRange::Suffix(n)) => (total - n.min(total), total),
    };
    Ok(Some(
        GetResult::new(data[s as usize..e as usize].to_vec()).with_total_size(total),
    ))
}

impl Store for FsStore {
    fn get<'a>(
        &'a self,
        key: &'a str,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        future::ready(serve(&self.root.join(key), &opts))
    }
    fn origin(&self) -> Origin {
        Origin::Local
    }
    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> impl Future<Output = Result<Option<Vec<String>>, Error>> + MaybeSend {
        let res = (|| {
            let Ok(rd) = fs::read_dir(self.root.join(prefix)) else {
                return Ok(None);
            };
            let mut v: Vec<String> = rd
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            v.sort();
            Ok(Some(v))
        })();
        future::ready(res)
    }
    fn get_external<'a>(
        &'a self,
        uri: &'a zarr_virtual::AuthorizedUri,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        let p = uri.as_str();
        let p = p.strip_prefix("file://").unwrap_or(p);
        future::ready(serve(Path::new(p), &opts))
    }
}

fn oracle_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("ZARR_VIRTUAL_ORACLE_DIR")
            .expect("ZARR_VIRTUAL_ORACLE_DIR must point at fixtures from tests/oracle/run.sh"),
    )
}

fn json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap_or_else(|e| panic!("{path:?}: {e}"))).unwrap()
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn opt_u64(v: &Value) -> Option<u64> {
    v.as_u64()
}

/// Read `key` with the reference's `[start, end)` / suffix semantics. `None` = absent.
async fn read_range<S: Store>(
    store: &S,
    key: &str,
    range: Option<GetRange>,
) -> Result<Option<Vec<u8>>, Error> {
    let mut opts = GetOptions::default();
    if let Some(r) = range {
        opts = opts.with_range(r);
    }
    Ok(store.get(key, opts).await?.map(|r| r.bytes.to_vec()))
}

fn mismatch(out: &mut Vec<String>, case: &str, field: &str, expected: String, actual: String) {
    let clip = |s: String| {
        if s.len() > 120 {
            format!("{}…({} chars)", &s[..120], s.len())
        } else {
            s
        }
    };
    if expected != actual {
        let (expected, actual) = (clip(expected), clip(actual));
        out.push(format!(
            "{case}: {field}: expected {expected}, zarr-virtual {actual}"
        ));
    }
}

fn show(v: &Result<Option<Vec<u8>>, Error>) -> String {
    match v {
        Ok(Some(b)) => hex(b),
        Ok(None) => "<missing>".into(),
        Err(e) => format!("<error {:?}>", e.kind()),
    }
}

// --------------------------------------------------------------------------------------------
// Kerchunk vs fsspec ReferenceFileSystem
// --------------------------------------------------------------------------------------------

async fn check_kerchunk(root: &Path, mismatches: &mut Vec<String>) -> usize {
    let expected = json(&root.join("expected.json"));
    let mut checked = 0;
    for (name, exp) in expected.as_object().unwrap() {
        let dir = root.join(name);
        let manifest_path = dir.join("manifest.json");
        let store = KerchunkStore::builder(FsStore { root: dir.clone() })
            .manifest_uri(manifest_path.to_string_lossy())
            .endpoints(EndpointPolicy::default().local_targets(LocalTargets::AnyPath))
            .parse(&fs::read(&manifest_path).unwrap())
            .unwrap_or_else(|e| panic!("{name}: parse: {e}"));

        // Full-object length per key, to classify ranges (fsspec clamps past-end ranges, the
        // `Store` contract rejects them: that stricter behaviour is intentional).
        let mut full = std::collections::BTreeMap::<String, Option<usize>>::new();
        for c in exp["cases"].as_array().unwrap() {
            if c["start"].is_null() && c["end"].is_null() {
                full.insert(
                    c["key"].as_str().unwrap().into(),
                    c["bytes"].as_str().map(|h| h.len() / 2),
                );
            }
        }
        // Object-valued references: fsspec serves `json.dumps(obj)`, zarr-virtual a compact
        // serialization, so only the JSON content is comparable (with numbers, and the bare
        // `NaN` / `Infinity` tokens of zarr-virtual#83, kept exactly as written).
        let json_keys: Vec<&str> = exp["json_keys"]
            .as_array()
            .map(|a| a.iter().map(|k| k.as_str().unwrap()).collect())
            .unwrap_or_default();
        for c in exp["cases"].as_array().unwrap() {
            let key = c["key"].as_str().unwrap();
            let (start, end) = (c["start"].as_i64(), c["end"].as_i64());
            let len = full[key];
            let want = c["bytes"].as_str().map(str::to_owned);
            let case = format!("kerchunk/{name}/{key} [{start:?}..{end:?}]");
            if json_keys.contains(&key) {
                let got = read_range(&store, key, None).await;
                let canon = |b: &[u8]| canonical_json(b).unwrap_or_else(|| "<unparseable>".into());
                mismatch(
                    mismatches,
                    &case,
                    "metadata json",
                    canon(&unhex(
                        want.as_deref().expect("object reference is present"),
                    )),
                    got.as_ref()
                        .ok()
                        .and_then(|o| o.as_deref())
                        .map_or_else(|| show(&got), canon),
                );
                checked += 1;
                continue;
            }
            let range = match (start, end) {
                (None, None) => None,
                (Some(s), None) if s < 0 => Some(GetRange::Suffix(s.unsigned_abs())),
                (Some(s), Some(e)) if s >= 0 && e >= s => {
                    // Past-end bounded ranges are an intentional divergence; skip them.
                    if len.is_some_and(|l| e as usize > l) {
                        let got = read_range(
                            &store,
                            key,
                            Some(GetRange::Bounded(
                                ByteRange::from_bounds(s as u64, e as u64).unwrap(),
                            )),
                        )
                        .await;
                        if !matches!(&got, Err(e) if e.kind() == ErrorKind::InvalidInput) {
                            mismatches.push(format!(
                                "{case}: field past-end: expected InvalidInput, zarr-virtual {}",
                                show(&got)
                            ));
                        }
                        checked += 1;
                        continue;
                    }
                    Some(GetRange::Bounded(
                        ByteRange::from_bounds(s as u64, e as u64).unwrap(),
                    ))
                }
                // Open-ended `start..` has no `GetRange` form: emulate with the known length.
                (Some(s), None) => {
                    let Some(l) = len else { continue };
                    let s = (s as usize).min(l);
                    let r = ByteRange::from_bounds(s as u64, l as u64).unwrap();
                    Some(GetRange::Bounded(r))
                }
                _ => continue,
            };
            let got = read_range(&store, key, range).await;
            let got_s = show(&got);
            let want_s = want.clone().unwrap_or_else(|| "<missing>".into());
            mismatch(mismatches, &case, "bytes", want_s, got_s);
            checked += 1;
        }

        // Batched reads (`get_many`, `get_ranges`) must agree with the single-read oracle.
        let keys: Vec<&str> = full
            .keys()
            .map(String::as_str)
            .filter(|k| !json_keys.contains(k))
            .collect();
        let many = store.get_many(&keys, 4).await.unwrap();
        for (&k, got) in keys.iter().zip(many) {
            let c = exp["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["key"] == *k && c["start"].is_null() && c["end"].is_null())
                .unwrap();
            mismatch(
                mismatches,
                &format!("kerchunk/{name}/{k} get_many"),
                "bytes",
                c["bytes"].as_str().unwrap_or("<missing>").to_owned(),
                got.map_or("<missing>".into(), |b| hex(&b)),
            );
            checked += 1;
            if let Some(Some(l)) = full.get(k).copied().map(|l| l.filter(|l| *l >= 3)) {
                let ranges = [
                    ByteRange::from_bounds(0, 1).unwrap(),
                    ByteRange::from_bounds(1, 3).unwrap(),
                    ByteRange::from_bounds(l as u64 - 1, l as u64).unwrap(),
                ];
                let got = store.get_ranges(k, &ranges, GetOptions::default()).await;
                let want: Vec<String> = ranges
                    .iter()
                    .map(|r| {
                        let hexs = c["bytes"].as_str().unwrap();
                        hexs[2 * r.offset() as usize..2 * r.end() as usize].to_owned()
                    })
                    .collect();
                let got = match got {
                    Ok(Some(v)) => v.iter().map(|b| hex(b)).collect::<Vec<_>>(),
                    other => vec![format!("{other:?}")],
                };
                mismatch(
                    mismatches,
                    &format!("kerchunk/{name}/{k} get_ranges"),
                    "bytes",
                    format!("{want:?}"),
                    format!("{got:?}"),
                );
                checked += 1;
            }
        }

        // Directory listings.
        for (prefix, names) in exp["listing"].as_object().unwrap() {
            let got = store.list_dir(prefix).await.unwrap();
            let case = format!("kerchunk/{name}/ls({prefix:?})");
            let want = serde_json::to_string(names).unwrap();
            let got = match got {
                Some(mut g) => {
                    g.sort();
                    serde_json::to_string(&g).unwrap()
                }
                None => "<none>".into(),
            };
            mismatch(mismatches, &case, "listing", want, got);
            checked += 1;
        }

        // Decoded metadata, against what zarr-python reads from the same documents. Non-finite
        // floats are spelled as Zarr's strings on both sides (zarr-virtual#83).
        let Some(want_nodes) = exp["nodes"].as_object() else {
            continue;
        };
        let h = match store.open_hierarchy().await {
            Ok(h) => h,
            Err(e) => {
                mismatches.push(format!("kerchunk/{name}: open_hierarchy: {e}"));
                continue;
            }
        };
        let mut want_paths: Vec<&str> = want_nodes.keys().map(String::as_str).collect();
        want_paths.sort();
        let got_paths: Vec<&str> = h.nodes().keys().map(String::as_str).collect();
        mismatch(
            mismatches,
            &format!("kerchunk/{name}"),
            "node paths",
            format!("{want_paths:?}"),
            format!("{got_paths:?}"),
        );
        for (path, n) in want_nodes {
            let case = format!("kerchunk/{name}/{path:?}");
            let (kind, attrs, fill) = match h.node(path) {
                Some(ZarrNode::Array(a)) => ("array", Some(&a.attributes), a.fill_value.clone()),
                Some(ZarrNode::Group(g)) => ("group", Some(&g.attributes), None),
                _ => ("<absent>", None, None),
            };
            mismatch(
                mismatches,
                &case,
                "kind",
                n["kind"].as_str().unwrap().into(),
                kind.into(),
            );
            mismatch(
                mismatches,
                &case,
                "attributes",
                n["attrs"].to_string(),
                attrs.map_or("<absent>".into(), |a| serde_json::json!(a).to_string()),
            );
            if kind == "array" {
                mismatch(
                    mismatches,
                    &case,
                    "fill_value",
                    n["fill_value"].to_string(),
                    fill.unwrap_or(Value::Null).to_string(),
                );
            }
            checked += 1;
        }
    }
    checked
}

// --------------------------------------------------------------------------------------------
// Icechunk vs the official Python implementation
// --------------------------------------------------------------------------------------------

async fn check_icechunk(root: &Path, mismatches: &mut Vec<String>) -> usize {
    let expected = json(&root.join("expected.json"));
    let label = root.file_name().unwrap().to_string_lossy().into_owned();
    let mut checked = 0;
    let backing = Arc::new(FsStore {
        root: root.join("repo"),
    });
    for (version, exp) in expected["versions"].as_object().unwrap() {
        let case = format!("icechunk/{label}/{version}");
        let r: IcechunkRef = version.parse().unwrap();
        let store = match IcechunkStore::builder(backing.clone())
            .version(r)
            .undeclared_containers(UndeclaredContainers::EndpointPolicyOnly)
            .endpoints(EndpointPolicy::default().local_targets(LocalTargets::AnyPath))
            .open()
            .await
        {
            Ok(s) => s,
            Err(e) => {
                mismatches.push(format!("{case}: open: {e}"));
                continue;
            }
        };
        mismatch(
            mismatches,
            &case,
            "snapshot id",
            exp["snapshot"].as_str().unwrap().into(),
            store.snapshot_id().to_string(),
        );

        // Hierarchy.
        let h = store.hierarchy();
        let want_nodes = exp["nodes"].as_object().unwrap();
        let got_paths: Vec<&str> = h
            .nodes()
            .keys()
            .map(String::as_str)
            .filter(|p| !p.is_empty())
            .collect();
        let mut want_paths: Vec<&str> = want_nodes.keys().map(String::as_str).collect();
        want_paths.sort();
        mismatch(
            mismatches,
            &case,
            "node paths",
            format!("{want_paths:?}"),
            format!("{got_paths:?}"),
        );
        for (path, n) in want_nodes {
            let node = h.node(path);
            let kind = match node {
                Some(ZarrNode::Array(_)) => "array",
                Some(ZarrNode::Group(_)) => "group",
                _ => "<absent>",
            };
            mismatch(
                mismatches,
                &format!("{case}/{path}"),
                "kind",
                n["kind"].as_str().unwrap().into(),
                kind.into(),
            );
            if let (Some(ZarrNode::Array(a)), "array") = (node, n["kind"].as_str().unwrap()) {
                let c = format!("{case}/{path}");
                mismatch(
                    mismatches,
                    &c,
                    "shape",
                    n["shape"].to_string(),
                    serde_json::to_string(&a.shape).unwrap(),
                );
                mismatch(
                    mismatches,
                    &c,
                    "chunk_shape",
                    n["chunks"].to_string(),
                    serde_json::to_string(&a.chunk_shape).unwrap(),
                );
                mismatch(
                    mismatches,
                    &c,
                    "data_type",
                    n["dtype"].as_str().unwrap().into(),
                    a.data_type.clone(),
                );
                mismatch(
                    mismatches,
                    &c,
                    "fill_value",
                    n["fill_value"].to_string(),
                    a.fill_value.clone().unwrap_or(Value::Null).to_string(),
                );
            }
            checked += 1;
        }

        // Keys: whole reads and ranges.
        for k in exp["keys"].as_array().unwrap() {
            let key = k["key"].as_str().unwrap();
            let kc = format!("{case}/{key}");
            let got = read_range(&store, key, None).await;
            let want = k["bytes"]
                .as_str()
                .map_or("<missing>".to_string(), str::to_owned);
            // `zarr.json` may be re-serialized (group documents are rebuilt from the snapshot),
            // so compare it structurally, but with every number kept as its exact source text
            // (zarr-virtual#84: `123456789012345678901234567890` must not become `1.2e29`).
            if key.ends_with("zarr.json") && k["bytes"].is_string() {
                let w = canonical_json(&unhex(k["bytes"].as_str().unwrap())).unwrap();
                let g = got
                    .as_ref()
                    .ok()
                    .and_then(|o| o.as_ref())
                    .and_then(|b| canonical_json(b));
                mismatch(
                    mismatches,
                    &kc,
                    "metadata json",
                    w,
                    g.unwrap_or_else(|| "<unparseable>".into()),
                );
            } else {
                mismatch(mismatches, &kc, "bytes", want, show(&got));
            }
            checked += 1;
            for r in k["ranges"].as_array().unwrap() {
                let (range, rc) = if let Some(n) = opt_u64(&r["suffix"]) {
                    (GetRange::Suffix(n), format!("{kc} suffix {n}"))
                } else {
                    let (s, e) = (r["start"].as_u64().unwrap(), r["end"].as_u64().unwrap());
                    (
                        GetRange::Bounded(ByteRange::from_bounds(s, e).unwrap()),
                        format!("{kc} [{s}..{e}]"),
                    )
                };
                let got = read_range(&store, key, Some(range)).await;
                mismatch(
                    mismatches,
                    &rc,
                    "bytes",
                    r["bytes"].as_str().unwrap().into(),
                    show(&got),
                );
                checked += 1;
            }
        }
    }
    checked
}

/// Canonical JSON text (sorted keys, last duplicate wins, no insignificant whitespace,
/// normalized string escapes) that keeps every number exactly as written, so precision loss is
/// a visible mismatch (`serde_json::Value` cannot even hold `10**400`).
fn canonical_json(bytes: &[u8]) -> Option<String> {
    use std::collections::BTreeMap;
    struct P<'a> {
        s: &'a str,
        i: usize,
    }
    impl P<'_> {
        fn ws(&mut self) {
            let rest = &self.s[self.i..];
            self.i += rest.len() - rest.trim_start_matches([' ', '\t', '\n', '\r']).len();
        }
        fn eat(&mut self, c: u8) -> bool {
            self.ws();
            let hit = self.s.as_bytes().get(self.i) == Some(&c);
            self.i += usize::from(hit);
            hit
        }
        fn string(&mut self) -> Option<String> {
            self.ws();
            let b = self.s.as_bytes();
            let start = self.i;
            (b.get(self.i)? == &b'"').then_some(())?;
            self.i += 1;
            while *b.get(self.i)? != b'"' {
                self.i += if b[self.i] == b'\\' { 2 } else { 1 };
            }
            self.i += 1;
            serde_json::from_str(&self.s[start..self.i]).ok()
        }
        fn value(&mut self) -> Option<String> {
            self.ws();
            Some(match *self.s.as_bytes().get(self.i)? {
                b'{' => {
                    self.i += 1;
                    let mut map = BTreeMap::new();
                    if !self.eat(b'}') {
                        loop {
                            let k = self.string()?;
                            self.eat(b':').then_some(())?;
                            map.insert(serde_json::to_string(&k).ok()?, self.value()?);
                            if self.eat(b'}') {
                                break;
                            }
                            self.eat(b',').then_some(())?;
                        }
                    }
                    let items: Vec<String> = map.iter().map(|(k, v)| format!("{k}:{v}")).collect();
                    format!("{{{}}}", items.join(","))
                }
                b'[' => {
                    self.i += 1;
                    let mut items = Vec::new();
                    if !self.eat(b']') {
                        loop {
                            items.push(self.value()?);
                            if self.eat(b']') {
                                break;
                            }
                            self.eat(b',').then_some(())?;
                        }
                    }
                    format!("[{}]", items.join(","))
                }
                b'"' => serde_json::to_string(&self.string()?).ok()?,
                _ => {
                    let rest = &self.s[self.i..];
                    let n = rest
                        .find(|c: char| !(c.is_ascii_alphanumeric() || "+-.".contains(c)))
                        .unwrap_or(rest.len());
                    (n > 0).then_some(())?;
                    self.i += n;
                    rest[..n].to_string()
                }
            })
        }
    }
    let mut p = P {
        s: std::str::from_utf8(bytes).ok()?,
        i: 0,
    };
    let out = p.value()?;
    p.ws();
    (p.i == p.s.len()).then_some(out)
}

#[test]
fn canonical_json_keeps_number_text_and_sorts_keys() {
    let big = format!("1{}", "0".repeat(400));
    let doc = format!(
        "{{ \"b\": [ {big}, -1.50e+3 ], \"a\": {{\"$serde_json::private::RawValue\":\"\\u0031\"}}, \"b\": {big} }}"
    );
    assert_eq!(
        canonical_json(doc.as_bytes()).unwrap(),
        format!(r#"{{"a":{{"$serde_json::private::RawValue":"1"}},"b":{big}}}"#)
    );
    assert_eq!(canonical_json(b"{} x"), None);
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
#[ignore = "needs fixtures from tests/oracle/run.sh (Python + network); see module docs"]
fn differential_oracle() {
    let root = oracle_dir();
    let mut mismatches = Vec::new();
    let mut checked = 0;
    futures_executor::block_on(async {
        let k = root.join("kerchunk");
        assert!(
            k.join("expected.json").exists(),
            "no kerchunk fixtures in {k:?}"
        );
        checked += check_kerchunk(&k, &mut mismatches).await;
        let ic = root.join("icechunk");
        let mut repos: Vec<PathBuf> = fs::read_dir(&ic)
            .unwrap_or_else(|_| panic!("no icechunk fixtures in {ic:?}"))
            .map(|e| e.unwrap().path())
            .filter(|p| p.join("expected.json").exists())
            .collect();
        repos.sort();
        assert!(!repos.is_empty(), "no icechunk repositories in {ic:?}");
        for r in repos {
            checked += check_icechunk(&r, &mut mismatches).await;
        }
    });
    eprintln!(
        "oracle: {checked} comparisons, {} mismatches",
        mismatches.len()
    );
    assert!(
        mismatches.is_empty(),
        "{} oracle mismatches:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}

#[cfg(unix)]
#[test]
fn oracle_runner_refuses_to_overwrite_existing_children() {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/oracle/run.sh");
    if !script.exists() {
        return;
    }
    let base = std::env::temp_dir().join(format!(
        "zarr-virtual-oracle-runner-test-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base);
    for child in ["kerchunk", "icechunk"] {
        let out = base.join(format!("case-{child}"));
        let sentinel = out.join(child).join("keep.txt");
        fs::create_dir_all(sentinel.parent().unwrap()).unwrap();
        fs::write(&sentinel, b"do-not-delete").unwrap();

        let status = std::process::Command::new("bash")
            .arg(&script)
            .arg(&out)
            .output()
            .expect("invoke tests/oracle/run.sh");
        assert!(
            !status.status.success(),
            "run.sh unexpectedly succeeded when {child} already existed"
        );
        assert_eq!(
            fs::read(&sentinel).unwrap(),
            b"do-not-delete",
            "run.sh deleted or modified pre-existing {child} data"
        );
    }
    let _ = fs::remove_dir_all(&base);
}
