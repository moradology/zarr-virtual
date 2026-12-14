//! JSON parsing that tolerates the three non-finite float tokens Python's `json` module emits.
//!
//! `zarr-python` (like anything built on `json.dumps`) writes `float("nan")` and `±inf` as the
//! bare tokens `NaN`, `Infinity` and `-Infinity` in `.zattrs` and `zarr.json` attributes, and
//! reads them back. They are not RFC 8259 JSON, so `serde_json` refuses the whole document.
//!
//! [`from_slice`] parses strictly first and only on failure looks for those tokens. A token is
//! accepted exactly where Python's `json.loads` accepts it: spelled exactly (`NaN`, `Infinity`,
//! `-Infinity`; never `nan`, `+Infinity`, `-NaN`, `NaNfoo` or `Infinity1`), in value position
//! (after `:`, after `[`, after a `,` inside an array, or as the whole document), and followed by
//! a delimiter. Text inside JSON strings is never touched, and every other deviation from JSON
//! is still an error, because the rewritten document goes back through `serde_json`.
//!
//! [`serde_json::Value`] cannot hold a non-finite number, so each token is decoded as the string
//! Zarr itself uses for that value (`"NaN"`, `"Infinity"`, `"-Infinity"`, as in `fill_value`).
//! Only this decoded view is normalized: stores keep serving the original bytes. Where a
//! document has to be re-serialized, [`from_slice_marked`] tags the tokens so that
//! [`NonFinite::to_vec`] can write them back bare.
//!
//! Icechunk `user_data` is not parsed here: Icechunk itself refuses these tokens on write, so
//! [`json_scan`](crate::json_scan) stays strict RFC 8259.

use serde_json::Value;

/// The accepted tokens, which are also the strings they decode to.
const TOKENS: [&str; 3] = ["NaN", "Infinity", "-Infinity"];

/// Parse `bytes` as JSON, also accepting bare `NaN` / `Infinity` / `-Infinity` values, which
/// decode to the strings `"NaN"` / `"Infinity"` / `"-Infinity"`.
pub(crate) fn from_slice(bytes: &[u8]) -> Result<Value, serde_json::Error> {
    let strict = match serde_json::from_slice(bytes) {
        Ok(v) => return Ok(v),
        Err(e) => e,
    };
    match quote_non_finite(bytes, "") {
        Some((normalized, _)) => serde_json::from_slice(&normalized),
        None => Err(strict),
    }
}

/// Remembers how the bare non-finite tokens of one document were tagged, so they can be told
/// apart from ordinary strings such as `"NaN"`.
#[cfg(any(test, feature = "kerchunk"))]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct NonFinite {
    /// Prefix of the tagged strings; `None` when the document had no bare token.
    prefix: Option<String>,
}

/// Like [`from_slice`], but a bare token decodes to a tagged string that the returned
/// [`NonFinite`] recognizes. Use [`NonFinite::to_vec`] to re-serialize (parts of) the value with
/// the tokens bare again; [`NonFinite::count`] tells whether a value holds any.
#[cfg(any(test, feature = "kerchunk"))]
pub(crate) fn from_slice_marked(bytes: &[u8]) -> Result<(Value, NonFinite), serde_json::Error> {
    let strict = match serde_json::from_slice(bytes) {
        Ok(v) => return Ok((v, NonFinite::default())),
        Err(e) => e,
    };
    let Some((plain, _)) = quote_non_finite(bytes, "") else {
        return Err(strict);
    };
    let plain: Value = serde_json::from_slice(&plain)?;
    // The tag must be a prefix that no string of the document starts with, so that afterwards
    // "starts with the tag" means "was a bare token" and nothing else. The raw text cannot be
    // searched for it (`\u` escapes), so the decoded strings are: `plain` holds every string
    // the tagged parse will hold, apart from the tokens themselves. That stays true when
    // duplicate keys make `serde_json` drop values (tokens or look-alike strings), because
    // tokens are never keys: both parses drop exactly the same members.
    let prefix = unused_prefix(&plain);
    drop(plain);
    let (tagged, _) = quote_non_finite(bytes, &prefix).ok_or(strict)?;
    let v: Value = serde_json::from_slice(&tagged)?;
    Ok((
        v,
        NonFinite {
            prefix: Some(prefix),
        },
    ))
}

/// Common start of every tag; a control character keeps it out of ordinary metadata.
#[cfg(any(test, feature = "kerchunk"))]
const TAG: &str = "\u{1}zarr-virtual:non-finite:";

/// A tag `"<TAG><n>:"` that no string in `v` (key or value) starts with: the smallest `n` not
/// used that way. One pass over `v`, whatever the document does to occupy candidates.
#[cfg(any(test, feature = "kerchunk"))]
fn unused_prefix(v: &Value) -> String {
    let mut used = std::collections::HashSet::new();
    let mut note = |s: &str| {
        // `<TAG><digits>:` is the only shape a candidate has. Digits that do not fit a `u64`
        // (or are empty) belong to no candidate.
        if let Some((n, _)) = s.strip_prefix(TAG).and_then(|rest| rest.split_once(':'))
            && let Ok(n) = n.parse::<u64>()
        {
            used.insert(n);
        }
    };
    let mut stack = vec![v];
    while let Some(v) = stack.pop() {
        match v {
            Value::String(s) => note(s),
            Value::Array(a) => stack.extend(a),
            Value::Object(o) => {
                for (k, v) in o {
                    note(k);
                    stack.push(v);
                }
            }
            _ => {}
        }
    }
    let n = (0u64..).find(|n| !used.contains(n)).unwrap_or(u64::MAX);
    format!("{TAG}{n}:")
}

#[cfg(any(test, feature = "kerchunk"))]
impl NonFinite {
    fn token<'a>(&self, s: &'a str) -> Option<&'a str> {
        let rest = s.strip_prefix(self.prefix.as_deref()?)?;
        TOKENS.contains(&rest).then_some(rest)
    }

    /// Number of tagged strings (as values or as keys) in `v`: non-zero means `v` holds a
    /// non-finite number, which only free-form metadata may. Iterative: `Value` nesting is
    /// bounded by `serde_json`'s recursion limit, but there is no need to rely on it.
    pub(crate) fn count(&self, v: &Value) -> usize {
        if self.prefix.is_none() {
            return 0;
        }
        let mut n = 0;
        let mut stack = vec![v];
        while let Some(v) = stack.pop() {
            match v {
                Value::String(s) => n += usize::from(self.token(s).is_some()),
                Value::Array(a) => stack.extend(a),
                Value::Object(o) => {
                    for (k, v) in o {
                        n += usize::from(self.token(k).is_some());
                        stack.push(v);
                    }
                }
                _ => {}
            }
        }
        n
    }

    /// Serialize `v` (the parsed document or any part of it) as compact JSON, writing tagged
    /// strings back as the bare tokens they came from.
    pub(crate) fn to_vec(&self, v: &Value) -> Result<Vec<u8>, serde_json::Error> {
        let out = serde_json::to_vec(v)?;
        let Some(prefix) = self.prefix.as_deref() else {
            return Ok(out);
        };
        // The tagged strings are the only ones starting with the prefix (chosen so when parsing),
        // and `serde_json` writes each one as a fixed byte sequence.
        let needles: Vec<(Vec<u8>, &str)> = TOKENS
            .iter()
            .map(|t| Ok((serde_json::to_vec(&format!("{prefix}{t}"))?, *t)))
            .collect::<Result<_, serde_json::Error>>()?;
        let mut restored = Vec::with_capacity(out.len());
        let mut i = 0;
        while i < out.len() {
            if out[i] != b'"' {
                restored.push(out[i]);
                i += 1;
            } else if let Some((n, t)) = needles.iter().find(|(n, _)| out[i..].starts_with(n)) {
                restored.extend_from_slice(t.as_bytes());
                i += n.len();
            } else {
                // Copy a whole string at once, so a needle is only ever matched at the opening
                // quote of a string and never inside one.
                let end = string_end(&out, i);
                restored.extend_from_slice(&out[i..end]);
                i = end;
            }
        }
        Ok(restored)
    }
}

/// Index just past the JSON string starting at `text[start] == b'"'` (or `text.len()` if it is
/// unterminated).
fn string_end(text: &[u8], start: usize) -> usize {
    let mut i = start + 1;
    while i < text.len() {
        match text[i] {
            b'"' => return i + 1,
            b'\\' => i += 2,
            _ => i += 1,
        }
    }
    text.len()
}

/// Rewrite each bare non-finite token in value position as the JSON string `"<prefix><token>"`.
///
/// Returns the rewritten text and the number of tokens rewritten, or `None` if there were none.
/// The result is only ever *more* acceptable than the input by those tokens: everything else is
/// copied verbatim for `serde_json` to judge.
fn quote_non_finite(text: &[u8], prefix: &str) -> Option<(Vec<u8>, usize)> {
    let quoted_prefix = serde_json::to_string(prefix).ok()?;
    let quoted_prefix = quoted_prefix.strip_suffix('"')?.as_bytes();
    let mut out: Vec<u8> = Vec::new();
    let mut replaced = 0usize;
    // Open containers, innermost last, and the last significant byte seen outside strings
    // (`0` at the start of the document, `"` after a string).
    let mut open: Vec<u8> = Vec::new();
    let mut prev = 0u8;
    let mut copied = 0usize;
    let mut i = 0usize;
    while i < text.len() {
        let b = text[i];
        match b {
            b'"' => {
                i = string_end(text, i);
                prev = b'"';
                continue;
            }
            b' ' | b'\t' | b'\n' | b'\r' => {
                i += 1;
                continue;
            }
            b'[' | b'{' => open.push(b),
            b']' | b'}' => {
                open.pop();
            }
            b'N' | b'I' | b'-' => {
                let value_position = match prev {
                    0 | b':' | b'[' => true,
                    b',' => open.last() == Some(&b'['),
                    _ => false,
                };
                let token = TOKENS
                    .iter()
                    .find(|t| text[i..].starts_with(t.as_bytes()))
                    .filter(|t| {
                        matches!(
                            text.get(i + t.len()),
                            None | Some(b' ' | b'\t' | b'\n' | b'\r' | b',' | b']' | b'}')
                        )
                    });
                if let (true, Some(token)) = (value_position, token) {
                    out.extend_from_slice(&text[copied..i]);
                    out.extend_from_slice(quoted_prefix);
                    out.extend_from_slice(token.as_bytes());
                    out.push(b'"');
                    i += token.len();
                    copied = i;
                    replaced += 1;
                    prev = b'"';
                    continue;
                }
            }
            _ => {}
        }
        prev = b;
        i += 1;
    }
    if replaced == 0 {
        return None;
    }
    out.extend_from_slice(&text[copied..]);
    Some((out, replaced))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn strict_json_is_unchanged() {
        let doc =
            br#"{"a":[1,2.5e3,true,null],"s":"NaN","t":"[NaN, Infinity]","k":{"NaN":"-Infinity"}}"#;
        let strict: Value = serde_json::from_slice(doc).unwrap();
        assert_eq!(from_slice(doc).unwrap(), strict);
        let (v, marks) = from_slice_marked(doc).unwrap();
        assert_eq!(v, strict);
        assert_eq!(marks, NonFinite::default());
        assert_eq!(
            marks.to_vec(&v).unwrap(),
            serde_json::to_vec(&strict).unwrap()
        );
    }

    #[test]
    fn accepts_python_non_finite_tokens() {
        // Exactly what `json.dumps` / zarr-python 3.4.2 write.
        let doc = b"{\n  \"valid_range\": [\n    NaN,\n    Infinity,\n    -Infinity\n  ],\n  \"x\": {\"a\": -Infinity, \"s\": \"NaN\"},\"n\":NaN}";
        assert_eq!(
            from_slice(doc).unwrap(),
            json!({
                "valid_range": ["NaN", "Infinity", "-Infinity"],
                "x": {"a": "-Infinity", "s": "NaN"},
                "n": "NaN",
            })
        );
        for (doc, want) in [
            (&b"NaN"[..], json!("NaN")),
            (b" -Infinity\n", json!("-Infinity")),
            (b"[Infinity]", json!(["Infinity"])),
            (
                b"[[NaN],{\"a\":[1,NaN]},NaN]",
                json!([["NaN"], {"a": [1, "NaN"]}, "NaN"]),
            ),
        ] {
            assert_eq!(from_slice(doc).unwrap(), want, "{doc:?}");
        }
    }

    #[test]
    fn strings_that_look_like_tokens_are_untouched() {
        let doc = br#"{"a":"NaN","b":"x, NaN]","c":"\"NaN","d\":NaN":1,"e":["Infinity",NaN],"f":"\\","g":NaN}"#;
        assert_eq!(
            from_slice(doc).unwrap(),
            json!({
                "a": "NaN", "b": "x, NaN]", "c": "\"NaN", "d\":NaN": 1,
                "e": ["Infinity", "NaN"], "f": "\\", "g": "NaN",
            })
        );
    }

    #[test]
    fn rejects_everything_python_rejects() {
        let bad: &[&[u8]] = &[
            b"{\"a\":nan}",
            b"{\"a\":NAN}",
            b"{\"a\":inf}",
            b"{\"a\":-inf}",
            b"{\"a\":infinity}",
            b"{\"a\":+Infinity}",
            b"{\"a\":+NaN}",
            b"{\"a\":-NaN}",
            b"{\"a\":--Infinity}",
            b"{\"a\":- Infinity}",
            b"{\"a\":NaNfoo}",
            b"{\"a\":NaN1}",
            b"{\"a\":Infinity1}",
            b"{\"a\":Infinity.0}",
            b"{\"a\":Infinitye5}",
            b"{\"a\":InfinityInfinity}",
            b"{\"a\":NaN\"x\"}",
            b"{\"a\":Na}",
            b"{\"a\":Infinit}",
            b"{\"a\":undefined}",
            // Tokens are values, never keys or separators.
            b"{NaN:1}",
            b"{\"a\":1,NaN}",
            b"{\"a\":1,NaN:2}",
            b"{\"a\":{NaN}}",
            b"[1,{NaN:1}]",
            b"{\"a\" NaN}",
            b"[NaN NaN]",
            b"[NaN,]",
            b"[,NaN]",
            b"NaN NaN",
            b"NaN,NaN",
            b"[NaN]]",
            b"{\"a\":NaN}}",
            b"[NaN",
            b"{\"a\":NaN",
            b"{\"a\":\"unterminated,\"b\":NaN}",
            b"{\"a\":NaN,}",
            b"{\"a\":NaN // c\n}",
            b"{'a':NaN}",
            b"",
            b"-",
            b"[1,}NaN]",
        ];
        for doc in bad {
            let shown = String::from_utf8_lossy(doc);
            assert!(from_slice(doc).is_err(), "{shown}");
            assert!(from_slice_marked(doc).is_err(), "{shown}");
        }
    }

    #[test]
    fn marked_values_round_trip_bare_tokens_and_keep_real_strings() {
        let doc =
            br#"{"m":{"NaN":"Infinity","a":[NaN,"NaN",-Infinity],"b":Infinity},"s":"-Infinity"}"#;
        let (v, marks) = from_slice_marked(doc).unwrap();
        assert_ne!(v["m"]["a"][0], json!("NaN"));
        assert_eq!(v["m"]["a"][1], json!("NaN"));
        assert_eq!(marks.count(&v), 3);
        assert_eq!(marks.count(&v["m"]["a"]), 2);
        assert_eq!(marks.count(&v["s"]), 0);
        assert_eq!(marks.to_vec(&v).unwrap(), doc.to_vec());
        assert_eq!(
            marks.to_vec(&v["m"]["a"]).unwrap(),
            br#"[NaN,"NaN",-Infinity]"#.to_vec()
        );
    }

    #[test]
    fn a_document_spelling_the_tag_itself_is_not_misread() {
        // The first candidate prefix, written both literally-escaped and via `\u` escapes.
        let doc = br#"{"a":NaN,"b":"\u0001zarr-virtual:non-finite:0:NaN","c":"\u0001zarr-virtual\u003anon-finite:0:Infinity"}"#;
        let (v, marks) = from_slice_marked(doc).unwrap();
        assert_eq!(marks.count(&v), 1);
        assert_eq!(v["b"], json!("\u{1}zarr-virtual:non-finite:0:NaN"));
        assert_eq!(v["c"], json!("\u{1}zarr-virtual:non-finite:0:Infinity"));
        // Only the real token is written back bare; the look-alike strings stay strings.
        assert_eq!(
            marks.to_vec(&v).unwrap(),
            br#"{"a":NaN,"b":"\u0001zarr-virtual:non-finite:0:NaN","c":"\u0001zarr-virtual:non-finite:0:Infinity"}"#.to_vec()
        );
        assert_eq!(from_slice(doc).unwrap()["a"], json!("NaN"));
    }

    #[test]
    fn a_document_cannot_occupy_every_tag() {
        // Far more candidates than any fixed number of retries, spelled several ways (plain
        // escape, `\u003a` for the colon, leading zeros, as keys), next to real tokens.
        let mut doc = String::from(r#"{"t":[NaN,-Infinity],"k":{"#);
        for n in 0..300 {
            let colon = if n % 2 == 0 { ":" } else { "\\u003a" };
            doc += &format!(
                r#""\u0001zarr-virtual:non-finite:{n}{colon}NaN":"\u0001zarr-virtual:non-finite:0{n}:Infinity","#
            );
        }
        doc += r#""z":Infinity},"s":"NaN"}"#;
        let (v, marks) = from_slice_marked(doc.as_bytes()).unwrap();
        assert_eq!(
            marks.prefix.as_deref(),
            Some("\u{1}zarr-virtual:non-finite:300:")
        );
        assert_eq!(marks.count(&v), 3);
        assert_eq!(marks.count(&v["k"]), 1);
        assert_eq!(v["k"].as_object().unwrap().len(), 301);
        assert_eq!(marks.to_vec(&v["t"]).unwrap(), b"[NaN,-Infinity]".to_vec());
        // Re-serializing restores exactly the three tokens and no look-alike.
        let again = marks.to_vec(&v).unwrap();
        assert_eq!(
            from_slice(&again).unwrap(),
            from_slice(doc.as_bytes()).unwrap()
        );
        let (v2, marks2) = from_slice_marked(&again).unwrap();
        assert_eq!(marks2.count(&v2), 3);
    }

    #[test]
    fn duplicate_keys_keep_the_last_value_like_serde_json() {
        // `serde_json` (like Python) keeps the last member; a dropped token must not matter.
        for (doc, plain, bare, count) in [
            (&br#"{"x": NaN, "x": 1}"#[..], json!({"x": 1}), &br#"{"x":1}"#[..], 0),
            (br#"{"x": 1, "x": NaN}"#, json!({"x": "NaN"}), br#"{"x":NaN}"#, 1),
            (br#"{"x":NaN,"x":Infinity}"#, json!({"x": "Infinity"}), br#"{"x":Infinity}"#, 1),
            (br#"{"x":NaN,"x":"NaN"}"#, json!({"x": "NaN"}), br#"{"x":"NaN"}"#, 0),
            (br#"{"x":"NaN","x":NaN}"#, json!({"x": "NaN"}), br#"{"x":NaN}"#, 1),
            (
                br#"{"a":{"x":[NaN,NaN],"x":1},"a":{"y":-Infinity,"y":[1,-Infinity]},"b":NaN}"#,
                json!({"a": {"y": [1, "-Infinity"]}, "b": "NaN"}),
                br#"{"a":{"y":[1,-Infinity]},"b":NaN}"#,
                2,
            ),
            // The reviewer's Kerchunk document.
            (
                br#"{"version":1,"refs":{".zattrs":{"x":NaN,"x":1}}}"#,
                json!({"version": 1, "refs": {".zattrs": {"x": 1}}}),
                br#"{"refs":{".zattrs":{"x":1}},"version":1}"#,
                0,
            ),
            // A dropped look-alike of the tag, and a surviving one, next to dropped tokens.
            (
                br#"{"x":"\u0001zarr-virtual:non-finite:0:NaN","x":NaN,"y":NaN,"y":"\u0001zarr-virtual:non-finite:1:NaN"}"#,
                json!({"x": "NaN", "y": "\u{1}zarr-virtual:non-finite:1:NaN"}),
                br#"{"x":NaN,"y":"\u0001zarr-virtual:non-finite:1:NaN"}"#,
                1,
            ),
        ] {
            let shown = String::from_utf8_lossy(doc);
            assert_eq!(from_slice(doc).unwrap(), plain, "{shown}");
            let (v, marks) = from_slice_marked(doc).unwrap();
            assert_eq!(marks.count(&v), count, "{shown}");
            assert_eq!(marks.to_vec(&v).unwrap(), bare.to_vec(), "{shown}");
        }
    }

    #[test]
    fn literal_token_strings_stay_strings_next_to_bare_tokens() {
        let doc = br#"{"a":NaN,"b":"NaN","c":["Infinity",Infinity,"-Infinity",-Infinity],"d":{"Infinity":"NaN","NaN":NaN}}"#;
        assert_eq!(
            from_slice(doc).unwrap(),
            json!({
                "a": "NaN", "b": "NaN",
                "c": ["Infinity", "Infinity", "-Infinity", "-Infinity"],
                "d": {"NaN": "NaN", "Infinity": "NaN"},
            })
        );
        let (v, marks) = from_slice_marked(doc).unwrap();
        assert_eq!(marks.count(&v), 4);
        assert_eq!(marks.count(&v["b"]), 0);
        assert_eq!(v["b"], json!("NaN"));
        assert_ne!(v["a"], json!("NaN"));
        assert_eq!(marks.count(&v["c"]), 2);
        assert_eq!(marks.count(&v["d"]), 1);
        assert_eq!(marks.to_vec(&v).unwrap(), doc.to_vec());
    }

    #[test]
    fn deep_nesting_is_an_error_not_a_stack_overflow() {
        let deep = format!("{}NaN", "[".repeat(1_000_000));
        assert!(from_slice(deep.as_bytes()).is_err());
        assert!(from_slice_marked(deep.as_bytes()).is_err());
        let closed = format!("{}NaN{}", "[".repeat(1000), "]".repeat(1000));
        assert!(from_slice(closed.as_bytes()).is_err());
    }
}
