//! A strict, allocation-light RFC 8259 JSON validator that slices a document's top-level object
//! into raw member texts.
//!
//! `serde_json::Value` cannot hold every valid JSON document: numbers beyond the `f64` range
//! (`1e400`, a 401-digit integer) are refused, and the crate-wide `serde_json/raw_value` feature
//! would change how *every* `Value` deserializes objects keyed `"$serde_json::private::RawValue"`.
//! This scanner instead validates the full grammar itself (arbitrary-precision numbers, any key)
//! and hands back each top-level member's value as its exact source text, so callers can
//! decode only the members they need and copy the rest verbatim.
//!
//! The scanner is iterative (no recursion), and refuses documents nested deeper than
//! [`MAX_DEPTH`], matching `serde_json`'s default recursion limit.

use crate::Error;

/// Maximum container nesting depth (the top-level object counts as depth 1).
pub(crate) const MAX_DEPTH: usize = 128;

/// One top-level member: its decoded key and its value's exact source text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RawMember<'a> {
    pub(crate) key: String,
    pub(crate) value: &'a str,
}

/// Validate `text` as a JSON document whose root is an object, and return its members in
/// document order (duplicates included; callers decide which one wins).
///
/// Rejects invalid UTF-8, a byte-order mark, comments, trailing commas, non-object roots,
/// invalid escapes or unpaired surrogates, raw control characters in strings, malformed
/// numbers, unclosed strings or containers, trailing data, and nesting beyond [`MAX_DEPTH`].
pub(crate) fn object_members(text: &[u8]) -> Result<Vec<RawMember<'_>>, Error> {
    let s = std::str::from_utf8(text)
        .map_err(|e| Error::invalid_metadata(format!("invalid JSON: not UTF-8 ({e})")))?;
    let mut p = Scanner { s, i: 0 };
    p.ws();
    if p.peek() != Some(b'{') {
        return Err(Error::invalid_metadata(
            "invalid JSON: document must be a JSON object",
        ));
    }
    p.i += 1;
    let mut members = Vec::new();
    p.ws();
    if !p.eat(b'}') {
        loop {
            p.ws();
            let key = p.key()?;
            p.ws();
            let start = p.i;
            p.value(1)?;
            members.push(RawMember {
                key,
                value: &s[start..p.i],
            });
            p.ws();
            match p.bump() {
                Some(b',') => {}
                Some(b'}') => break,
                _ => return Err(p.err("expected ',' or '}'")),
            }
        }
    }
    p.ws();
    if p.i != s.len() {
        return Err(p.err("trailing characters after the document"));
    }
    Ok(members)
}

struct Scanner<'a> {
    s: &'a str,
    i: usize,
}

impl Scanner<'_> {
    fn bytes(&self) -> &[u8] {
        self.s.as_bytes()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes().get(self.i).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.i += 1;
        Some(b)
    }

    fn eat(&mut self, b: u8) -> bool {
        if self.peek() == Some(b) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn err(&self, what: &str) -> Error {
        Error::invalid_metadata(format!("invalid JSON at byte {}: {what}", self.i))
    }

    fn ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.i += 1;
        }
    }

    /// An object key followed by `:` (and any whitespace before it), decoded.
    fn key(&mut self) -> Result<String, Error> {
        let start = self.i;
        self.string()?;
        let key = serde_json::from_str::<String>(&self.s[start..self.i])
            .map_err(|e| self.err(&format!("bad object key ({e})")))?;
        self.ws();
        if !self.eat(b':') {
            return Err(self.err("expected ':'"));
        }
        Ok(key)
    }

    /// One complete JSON value starting at the current position (after whitespace), nested
    /// inside `depth` already-open containers. Iterative, so input cannot exhaust the stack.
    fn value(&mut self, depth: usize) -> Result<(), Error> {
        // Closing byte of each open container, innermost last.
        let mut open: Vec<u8> = Vec::new();
        loop {
            self.ws();
            match self.peek() {
                Some(c @ (b'{' | b'[')) => {
                    self.i += 1;
                    if depth + open.len() + 1 > MAX_DEPTH {
                        return Err(self.err("nesting too deep"));
                    }
                    let close = if c == b'{' { b'}' } else { b']' };
                    self.ws();
                    if !self.eat(close) {
                        open.push(close);
                        if close == b'}' {
                            self.ws();
                            self.key()?;
                        }
                        continue;
                    }
                }
                Some(b'"') => self.string()?,
                Some(b'-' | b'0'..=b'9') => self.number()?,
                Some(b't') => self.literal("true")?,
                Some(b'f') => self.literal("false")?,
                Some(b'n') => self.literal("null")?,
                _ => return Err(self.err("expected a JSON value")),
            }
            // A value just ended: close containers or move on to the next element.
            loop {
                let Some(&close) = open.last() else {
                    return Ok(());
                };
                self.ws();
                match self.bump() {
                    Some(b',') => {
                        if close == b'}' {
                            self.ws();
                            self.key()?;
                        }
                        break;
                    }
                    Some(b) if b == close => {
                        open.pop();
                    }
                    _ => {
                        return Err(self.err(if close == b'}' {
                            "expected ',' or '}'"
                        } else {
                            "expected ',' or ']'"
                        }));
                    }
                }
            }
        }
    }

    fn literal(&mut self, word: &str) -> Result<(), Error> {
        if self.bytes()[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(())
        } else {
            Err(self.err("invalid literal"))
        }
    }

    fn digits(&mut self) -> usize {
        let start = self.i;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.i += 1;
        }
        self.i - start
    }

    /// `-? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?`, of any length.
    fn number(&mut self) -> Result<(), Error> {
        self.eat(b'-');
        match self.peek() {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                self.digits();
            }
            _ => return Err(self.err("invalid number")),
        }
        if self.eat(b'.') && self.digits() == 0 {
            return Err(self.err("invalid number: no digits after '.'"));
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.i += 1;
            if !self.eat(b'+') {
                self.eat(b'-');
            }
            if self.digits() == 0 {
                return Err(self.err("invalid number: no exponent digits"));
            }
        }
        Ok(())
    }

    fn hex4(&mut self) -> Result<u16, Error> {
        let h = self
            .bytes()
            .get(self.i..self.i + 4)
            .and_then(|h| std::str::from_utf8(h).ok())
            .filter(|h| h.bytes().all(|b| b.is_ascii_hexdigit()))
            .and_then(|h| u16::from_str_radix(h, 16).ok())
            .ok_or_else(|| self.err("invalid \\u escape"))?;
        self.i += 4;
        Ok(h)
    }

    fn string(&mut self) -> Result<(), Error> {
        if !self.eat(b'"') {
            return Err(self.err("expected a string"));
        }
        loop {
            match self.bump() {
                None => return Err(self.err("unterminated string")),
                Some(b'"') => return Ok(()),
                Some(b'\\') => match self.bump() {
                    Some(b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => {}
                    Some(b'u') => {
                        let u = self.hex4()?;
                        if (0xD800..0xDC00).contains(&u) {
                            if !(self.eat(b'\\') && self.eat(b'u')) {
                                return Err(self.err("unpaired surrogate escape"));
                            }
                            if !(0xDC00..0xE000).contains(&self.hex4()?) {
                                return Err(self.err("unpaired surrogate escape"));
                            }
                        } else if (0xDC00..0xE000).contains(&u) {
                            return Err(self.err("unpaired surrogate escape"));
                        }
                    }
                    _ => return Err(self.err("invalid escape")),
                },
                Some(0x00..=0x1f) => return Err(self.err("control character in string")),
                Some(_) => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;

    fn members(text: &str) -> Vec<(String, String)> {
        object_members(text.as_bytes())
            .unwrap()
            .into_iter()
            .map(|m| (m.key, m.value.to_string()))
            .collect()
    }

    #[test]
    fn slices_members_verbatim() {
        let big = format!("1{}", "0".repeat(400));
        let doc = format!(
            " {{ \"a\" : {big} , \"$serde_json::private::RawValue\":\"123\",\"n\":{{\"x\":[1, -0.5e+3, true,null,\"\\u00e9\\ud83d\\ude00\"]}}, \"a\":[] }} \n"
        );
        assert_eq!(
            members(&doc),
            vec![
                ("a".into(), big),
                ("$serde_json::private::RawValue".into(), "\"123\"".into()),
                (
                    "n".into(),
                    "{\"x\":[1, -0.5e+3, true,null,\"\\u00e9\\ud83d\\ude00\"]}".into()
                ),
                ("a".into(), "[]".into()),
            ]
        );
        assert!(members("{}").is_empty());
        assert_eq!(
            members(r#"{"k\n\"":{}}"#),
            vec![("k\n\"".into(), "{}".into())]
        );
    }

    #[test]
    fn rejects_invalid_json() {
        let bad: &[&[u8]] = &[
            b"",
            b"   ",
            b"[]",
            b"1",
            b"\"s\"",
            b"null",
            b"\xEF\xBB\xBF{}",
            b"{",
            b"{\"a\":1",
            b"{\"a\":1,}",
            b"{\"a\":[1,]}",
            b"{\"a\":[1 2]}",
            b"{,}",
            b"{\"a\" 1}",
            b"{a:1}",
            b"{'a':1}",
            b"{\"a\":1} x",
            b"{\"a\":1}{}",
            b"{} // c",
            b"{/* c */}",
            b"{\"a\":01}",
            b"{\"a\":1.}",
            b"{\"a\":.5}",
            b"{\"a\":1e}",
            b"{\"a\":+1}",
            b"{\"a\":-}",
            b"{\"a\":NaN}",
            b"{\"a\":Infinity}",
            b"{\"a\":tru}",
            b"{\"a\":\"\\x\"}",
            b"{\"a\":\"\\u12\"}",
            b"{\"a\":\"\\ud800\"}",
            b"{\"a\":\"\\udc00\"}",
            b"{\"a\":\"\\ud800\\u0041\"}",
            b"{\"a\":\"tab\there\"}",
            b"{\"a\":\"unterminated}",
            b"{\"a\":\"\xFF\"}",
            b"{\"a\":[}",
            b"{\"a\":{]}",
            b"{\"a\":{\"b\"}}",
        ];
        for doc in bad {
            let err = object_members(doc).expect_err(&String::from_utf8_lossy(doc));
            assert_eq!(err.kind(), ErrorKind::InvalidMetadata, "{doc:?}");
        }
    }

    #[test]
    fn nesting_is_bounded_without_recursion() {
        let nest = |n: usize| format!("{{\"a\":{}1{}}}", "[".repeat(n), "]".repeat(n));
        assert!(object_members(nest(MAX_DEPTH - 1).as_bytes()).is_ok());
        assert!(object_members(nest(MAX_DEPTH).as_bytes()).is_err());
        // Far deeper than any thread stack could recurse: still a clean error.
        let deep = format!("{{\"a\":{}", "[{\"b\":".repeat(1_000_000));
        assert!(object_members(deep.as_bytes()).is_err());
        let unclosed = format!("{{\"a\":{}", "[".repeat(1_000_000));
        assert!(object_members(unclosed.as_bytes()).is_err());
    }
}
