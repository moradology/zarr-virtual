//! URI scheme classification and RFC 3986 relative-reference resolution.

/// Case-insensitive URI scheme classification shared by [`is_remote_uri`],
/// base resolution, and [`EndpointPolicy::authorize`](crate::EndpointPolicy::authorize).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UriSchemeClass {
    /// `http://` or `https://` (case-insensitive).
    Http,
    /// Remote object-store scheme (`s3://`, `gs://`, `az://`, `abfs://`, `abfss://`).
    ObjectStore,
    /// GDAL remote virtual filesystem (`/vsicurl/http(s)://`, `/vsis3/`, `/vsigs/`, `/vsiaz/`).
    VsiRemote,
    /// `file://` (case-insensitive).
    File,
    /// Any other syntactically valid `<scheme>://` (e.g. `ftp://`, `mem://`).
    Other,
}

impl UriSchemeClass {
    /// Whether this scheme addresses a remote/cloud resource rather than a local path.
    #[must_use]
    pub(crate) const fn is_remote(self) -> bool {
        matches!(self, Self::Http | Self::ObjectStore | Self::VsiRemote)
    }
}

fn is_valid_uri_scheme(scheme: &str) -> bool {
    let mut b = scheme.bytes();
    b.next().is_some_and(|c| c.is_ascii_alphabetic())
        && b.all(|c| c.is_ascii_alphanumeric() || matches!(c, b'+' | b'-' | b'.'))
}

fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.get(..prefix.len())
        .is_some_and(|h| h.eq_ignore_ascii_case(prefix))
}

fn split_scheme_origin(base: &str) -> Option<(&str, &str, &str, bool)> {
    let scheme_end = base.find("://")?;
    let after = scheme_end + 3;
    let rest = &base[after..];
    let (origin, path) = match rest.find('/') {
        Some(at) => (&base[..after + at], &rest[at..]),
        None => (base, ""),
    };
    Some((&base[..scheme_end], origin, path, origin.len() > after))
}

fn split_vsi_origin(base: &str) -> Option<(&str, &str)> {
    if let Some(inner) = base.strip_prefix("/vsicurl/") {
        let (_, inner_origin, path, has_host) = split_scheme_origin(inner)?;
        return has_host.then(|| (&base[.."/vsicurl/".len() + inner_origin.len()], path));
    }
    for prefix in ["/vsis3/", "/vsigs/", "/vsiaz/"] {
        if let Some(rest) = base.strip_prefix(prefix) {
            let (bucket, path) = match rest.find('/') {
                Some(at) => (&rest[..at], &rest[at..]),
                None => (rest, ""),
            };
            return (!bucket.is_empty()).then(|| (&base[..prefix.len() + bucket.len()], path));
        }
    }
    None
}

/// Classify a URI's scheme case-insensitively per RFC 3986, including GDAL remote `/vsi*` paths.
#[must_use]
pub(crate) fn classify_uri_scheme(uri: &str) -> Option<UriSchemeClass> {
    let trimmed = uri.trim();
    if let Some(rest) = trimmed.strip_prefix("/vsicurl/") {
        return (starts_with_ignore_ascii_case(rest, "http://")
            || starts_with_ignore_ascii_case(rest, "https://"))
        .then_some(UriSchemeClass::VsiRemote);
    }
    if ["/vsis3/", "/vsigs/", "/vsiaz/"]
        .iter()
        .any(|p| trimmed.starts_with(p))
    {
        return Some(UriSchemeClass::VsiRemote);
    }
    let scheme = &trimmed[..trimmed.find("://")?];
    if !is_valid_uri_scheme(scheme) {
        return None;
    }
    if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
        Some(UriSchemeClass::Http)
    } else if ["s3", "gs", "az", "abfs", "abfss"]
        .iter()
        .any(|s| scheme.eq_ignore_ascii_case(s))
    {
        Some(UriSchemeClass::ObjectStore)
    } else if scheme.eq_ignore_ascii_case("file") {
        Some(UriSchemeClass::File)
    } else {
        Some(UriSchemeClass::Other)
    }
}

/// Returns `true` if `uri` uses an explicit remote protocol (`http(s)://`, `s3://`, `gs://`,
/// `az://`, `abfs(s)://`, `/vsicurl/http(s)://`, `/vsis3/`, `/vsigs/`, `/vsiaz/`), case-insensitively.
#[must_use]
pub(crate) fn is_remote_uri(uri: &str) -> bool {
    classify_uri_scheme(uri).is_some_and(UriSchemeClass::is_remote)
}

/// Classification of a valid base URI or absolute filesystem path for relative resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UriBase<'a> {
    /// `http(s)://host[:port][/path]` (case-insensitive scheme).
    Http {
        scheme: &'a str,
        origin: &'a str,
        path: &'a str,
        query: Option<&'a str>,
    },
    /// Object-store, `file://`, or other scheme-with-authority URI.
    AuthorityUri {
        origin: &'a str,
        path: &'a str,
        query: Option<&'a str>,
    },
    /// Absolute local filesystem path (`/dir/item.json`).
    Filesystem {
        path: &'a str,
        query: Option<&'a str>,
    },
}

/// Parse `raw` as a valid HTTP, authority (`<scheme>://host`), or absolute filesystem base URI.
#[must_use]
pub(crate) fn classify_uri_base(raw: &str) -> Option<UriBase<'_>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let no_frag = trimmed.split('#').next().unwrap_or(trimmed);
    let (base, query) = match no_frag.find('?') {
        Some(at) => (&no_frag[..at], Some(&no_frag[at..])),
        None => (no_frag, None),
    };
    match classify_uri_scheme(trimmed) {
        Some(UriSchemeClass::VsiRemote) => {
            let (origin, path) = split_vsi_origin(base)?;
            Some(UriBase::AuthorityUri {
                origin,
                path,
                query,
            })
        }
        Some(sc) => {
            let (scheme, origin, path, has_host) = split_scheme_origin(base)?;
            match sc {
                UriSchemeClass::Http if has_host => Some(UriBase::Http {
                    scheme,
                    origin,
                    path,
                    query,
                }),
                UriSchemeClass::ObjectStore | UriSchemeClass::Other if has_host => {
                    Some(UriBase::AuthorityUri {
                        origin,
                        path,
                        query,
                    })
                }
                UriSchemeClass::File => Some(UriBase::AuthorityUri {
                    origin,
                    path,
                    query,
                }),
                _ => None,
            }
        }
        None => (base.starts_with('/') && !base.starts_with("//"))
            .then_some(UriBase::Filesystem { path: base, query }),
    }
}

/// RFC 3986 Section 5.2.4 `remove_dot_segments`, preserving significant empty path segments.
#[must_use]
pub(crate) fn remove_dot_segments(mut input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    while !input.is_empty() {
        if let Some(rest) = input
            .strip_prefix("../")
            .or_else(|| input.strip_prefix("./"))
        {
            input = rest;
        } else if input.starts_with("/./") {
            input = &input[2..];
        } else if input == "/." {
            input = "/";
        } else if input.starts_with("/../") || input == "/.." {
            input = if input == "/.." { "/" } else { &input[3..] };
            match output.rfind('/') {
                Some(idx) => output.truncate(idx),
                None => output.clear(),
            }
        } else if input == "." || input == ".." {
            input = "";
        } else {
            let seg_end = match input.strip_prefix('/') {
                Some(rest) => rest.find('/').map_or(input.len(), |i| i + 1),
                None => input.find('/').unwrap_or(input.len()),
            };
            output.push_str(&input[..seg_end]);
            input = &input[seg_end..];
        }
    }
    output
}

/// Merge a non-empty relative or root-relative URI path against `base_path` per RFC 3986 §5.2.3-4.
#[must_use]
pub(crate) fn resolve_uri_path(
    base_has_authority: bool,
    base_path: &str,
    href_path: &str,
) -> String {
    if href_path.starts_with('/') {
        return remove_dot_segments(href_path);
    }
    let merged = if base_has_authority && base_path.is_empty() {
        format!("/{href_path}")
    } else if let Some(idx) = base_path.rfind('/') {
        format!("{}{href_path}", &base_path[..=idx])
    } else {
        href_path.to_string()
    };
    remove_dot_segments(&merged)
}

/// Resolve a non-absolute `href` against a classified [`UriBase`] per RFC 3986 Section 5.2.
#[must_use]
pub(crate) fn resolve_against_base(base: UriBase<'_>, href: &str) -> Option<String> {
    if href.starts_with("//") {
        return match base {
            UriBase::Http { scheme, .. } => {
                let (before_suffix, suffix) = match href.find(['?', '#']) {
                    Some(at) => (&href[..at], &href[at..]),
                    None => (href, ""),
                };
                let rest = &before_suffix[2..];
                match rest.find('/') {
                    Some(at) => {
                        let auth = &before_suffix[..2 + at];
                        let norm = remove_dot_segments(&rest[at..]);
                        Some(format!("{scheme}:{auth}{norm}{suffix}"))
                    }
                    None => Some(format!("{scheme}:{before_suffix}{suffix}")),
                }
            }
            _ => None,
        };
    }
    let (href_path, href_suffix) = match href.find(['?', '#']) {
        Some(at) => (&href[..at], &href[at..]),
        None => (href, ""),
    };
    let (origin, path, query, has_auth) = match base {
        UriBase::Http {
            origin,
            path,
            query,
            ..
        }
        | UriBase::AuthorityUri {
            origin,
            path,
            query,
            ..
        } => (origin, path, query, true),
        UriBase::Filesystem { path, query } => ("", path, query, false),
    };
    if href_path.is_empty() {
        let q = if href_suffix.starts_with('?') {
            ""
        } else {
            query.unwrap_or("")
        };
        return Some(format!("{origin}{path}{q}{href_suffix}"));
    }
    let normalized = resolve_uri_path(has_auth, path, href_path);
    Some(format!("{origin}{normalized}{href_suffix}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_remote_schemes_case_insensitively() {
        for remote in [
            "http://x/a",
            "HTTPS://x/a",
            " s3://b/k",
            "gs://b/k",
            "az://c/b",
            "/vsis3/b/k",
        ] {
            assert!(is_remote_uri(remote), "{remote}");
        }
        for local in [
            "file:///etc/passwd",
            "/tmp/a.tif",
            "rel/a.tif",
            "ftp://x/a",
            "/vsicurl/file:///x",
        ] {
            assert!(!is_remote_uri(local), "{local}");
        }
    }

    #[test]
    fn resolves_relative_references() {
        let base = classify_uri_base("https://cdn.example/refs/manifest.json?sig=abc").unwrap();
        assert_eq!(
            resolve_against_base(base, "../data/a.nc").as_deref(),
            Some("https://cdn.example/data/a.nc")
        );
        assert_eq!(
            resolve_against_base(base, "./whole.bin").as_deref(),
            Some("https://cdn.example/refs/whole.bin")
        );
        assert_eq!(
            resolve_against_base(base, "//other.example/a/../b.nc?q=1#f").as_deref(),
            Some("https://other.example/b.nc?q=1#f")
        );
        let fs = classify_uri_base("/data/refs/m.json").unwrap();
        assert_eq!(
            resolve_against_base(fs, "a.nc").as_deref(),
            Some("/data/refs/a.nc")
        );
        assert!(classify_uri_base("relative/m.json").is_none());
    }

    #[test]
    fn removes_dot_segments() {
        assert_eq!(remove_dot_segments("/a/b/../c/./d"), "/a/c/d");
        assert_eq!(remove_dot_segments("/a/../../b"), "/b");
    }
}
