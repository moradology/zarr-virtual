//! Small path / URI text helpers.

fn decode_percent_once(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let (Some(h1), Some(h2)) = (
                (b[i + 1] as char).to_digit(16),
                (b[i + 2] as char).to_digit(16),
            )
        {
            let byte = ((h1 << 4) | h2) as u8;
            if byte.is_ascii() {
                out.push(byte as char);
                i += 3;
                continue;
            }
        }
        out.push(b[i] as char);
        i += 1;
    }
    out
}

/// Inspect the input and up to two successive ASCII percent-decodings for control characters,
/// encoded dots or separators, and parent (`..`) segments. Both slash styles delimit segments.
/// Set `reject_backslash` to reject any literal backslash as well.
pub(crate) fn has_encoded_traversal_or_control(inspect: &str, reject_backslash: bool) -> bool {
    let mut cur = inspect.to_string();
    for _ in 0..3 {
        if cur.bytes().any(|b| b <= 0x1f || b == 0x7f) || (reject_backslash && cur.contains('\\')) {
            return true;
        }
        let lower = cur.to_ascii_lowercase();
        if lower.contains("%2e") || lower.contains("%2f") || lower.contains("%5c") {
            return true;
        }
        if cur.split(['/', '\\']).any(|seg| seg == "..") {
            return true;
        }
        let next = decode_percent_once(&cur);
        if next == cur {
            break;
        }
        cur = next;
    }
    false
}

/// Join `base_dir` and `rel_path` collapsing `.` / `..` / empty segments.
///
/// When `clamp_at_root` is `true`, `..` segments above the root are dropped (URI paths and
/// absolute filesystem paths); when `false`, leading `..` segments are preserved (relative
/// filesystem paths).
#[cfg_attr(not(feature = "kerchunk"), allow(dead_code))]
pub(crate) fn normalize_path_segments(
    base_dir: &str,
    rel_path: &str,
    clamp_at_root: bool,
) -> String {
    let mut stack: Vec<&str> = base_dir.split('/').filter(|s| !s.is_empty()).collect();
    for seg in rel_path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if let Some(&last) = stack.last() {
                    if last == ".." {
                        stack.push("..");
                    } else {
                        stack.pop();
                    }
                } else if !clamp_at_root {
                    stack.push("..");
                }
            }
            other => stack.push(other),
        }
    }
    stack.join("/")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_segments() {
        assert_eq!(normalize_path_segments("a/b", "../c/./d", false), "a/c/d");
        assert_eq!(normalize_path_segments("", "../x", false), "../x");
        assert_eq!(normalize_path_segments("", "../x", true), "x");
    }

    #[test]
    fn detects_traversal() {
        assert!(has_encoded_traversal_or_control("a/../b", true));
        assert!(has_encoded_traversal_or_control("a/%2e%2e/b", true));
        assert!(has_encoded_traversal_or_control("a/%252e%252e/b", true));
        assert!(has_encoded_traversal_or_control("a\\b", true));
        assert!(!has_encoded_traversal_or_control("a\\b", false));
        assert!(!has_encoded_traversal_or_control("a/b/c.tif", true));
    }
}
