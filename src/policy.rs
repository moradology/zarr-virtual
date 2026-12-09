//! Endpoint authorization for external (virtual) chunk targets.
//!
//! The crate performs no I/O, so it cannot see DNS answers or HTTP redirects. What it *can* do is
//! classify every target a manifest resolves to and refuse the obviously dangerous ones before any
//! backend read is issued:
//!
//! - **Origin.** A store whose origin is remote (an `http(s)://` / object-store manifest, or a
//!   backend whose [`ZarrStore::is_remote_store`](crate::ZarrStore::is_remote_store) is `true`)
//!   never resolves targets to local paths, `file://`, or unknown schemes.
//! - **Allowlist.** [`VirtualStoreConfig::allowed_url_prefixes`] restricts targets to explicit
//!   prefixes matched at a clean boundary. A match is an explicit authorization.
//! - **Private networks.** Without an allowlist match, and unless
//!   [`VirtualStoreConfig::deny_private_network_targets`] is turned off, remote targets naming a
//!   loopback / private / link-local / CGNAT / multicast / unspecified IP literal, `localhost`, or
//!   a cloud metadata hostname are refused.
//! - **Filesystem roots.** Local targets must be free of `..` segments, control characters and
//!   percent-encoded separators, and must sit under
//!   [`VirtualStoreConfig::local_target_roots`] when configured.
//!
//! Adapters that perform network I/O remain responsible for what only they can observe: validate
//! the *resolved* address of every connection with [`is_private_network_addr`] (DNS rebinding),
//! and either disable redirect following or authorize every hop with [`authorize_redirect`].

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use crate::config::VirtualStoreConfig;
use crate::error::VirtualStoreError;
use crate::text::has_encoded_traversal_or_control;
use crate::uri::{UriSchemeClass, classify_uri_scheme, is_remote_uri};
use crate::virtual_store::is_allowed_by_prefixes;

fn forbidden(uri: &str) -> VirtualStoreError {
    VirtualStoreError::Forbidden(uri.to_string())
}

fn has_control(uri: &str) -> bool {
    uri.bytes().any(|b| b <= 0x1f || b == 0x7f)
}

/// Minimal origin check shared by every store, independent of any [`VirtualStoreConfig`]:
/// rejects empty targets and control characters, and (when `remote_origin`) any target that is
/// not an explicit remote URI.
///
/// This is what the default [`ZarrStore::check_external_uri`](crate::ZarrStore::check_external_uri)
/// applies.
pub fn check_origin(remote_origin: bool, uri: &str) -> Result<(), VirtualStoreError> {
    if uri.trim().is_empty() || has_control(uri) {
        return Err(forbidden(uri));
    }
    if remote_origin && !is_remote_uri(uri) {
        return Err(forbidden(uri));
    }
    Ok(())
}

/// Authorize an external target `uri` resolved from an untrusted manifest.
///
/// `remote_origin` states whether the manifest (or its backing store) came from a non-local
/// origin. See the [module documentation](self) for the full rule set. Returns
/// [`VirtualStoreError::Forbidden`] on refusal; never performs I/O.
///
/// ```
/// use zarr_virtual::{VirtualStoreConfig, policy::authorize_endpoint};
///
/// let cfg = VirtualStoreConfig::default();
/// assert!(authorize_endpoint(&cfg, true, "https://data.example.com/a.nc").is_ok());
/// assert!(authorize_endpoint(&cfg, true, "/etc/passwd").is_err());
/// assert!(authorize_endpoint(&cfg, true, "http://169.254.169.254/latest/meta-data").is_err());
/// assert!(authorize_endpoint(&cfg, false, "../../etc/passwd").is_err());
/// ```
pub fn authorize_endpoint(
    config: &VirtualStoreConfig,
    remote_origin: bool,
    uri: &str,
) -> Result<(), VirtualStoreError> {
    check_origin(remote_origin, uri)?;
    if is_remote_uri(uri) {
        if let Some(prefixes) = &config.allowed_url_prefixes {
            // An explicit allowlist match is an explicit authorization of that endpoint.
            return if is_allowed_by_prefixes(prefixes, uri) {
                Ok(())
            } else {
                Err(forbidden(uri))
            };
        }
        if config.deny_private_network_targets && targets_private_network(uri) {
            return Err(forbidden(uri));
        }
        return Ok(());
    }

    // Local (or unknown-scheme) target, reachable only from a local origin.
    if let Some(prefixes) = &config.allowed_url_prefixes
        && !is_allowed_by_prefixes(prefixes, uri)
    {
        return Err(forbidden(uri));
    }
    if has_encoded_traversal_or_control(uri, false) {
        return Err(forbidden(uri));
    }
    if let Some(roots) = &config.local_target_roots {
        let path = strip_file_scheme(uri);
        if !roots.iter().any(|root| local_root_contains(root, path)) {
            return Err(forbidden(uri));
        }
    }
    Ok(())
}

/// Authorize an HTTP redirect from `from_uri` to `to_uri` for an adapter that follows redirects.
///
/// The redirect target is treated as remote-origin (it may never land on a local path), must pass
/// [`authorize_endpoint`], and may not downgrade `https` to `http`.
pub fn authorize_redirect(
    config: &VirtualStoreConfig,
    from_uri: &str,
    to_uri: &str,
) -> Result<(), VirtualStoreError> {
    authorize_endpoint(config, true, to_uri)?;
    let lower_from = from_uri.trim().to_ascii_lowercase();
    let lower_to = to_uri.trim().to_ascii_lowercase();
    let from_https =
        lower_from.starts_with("https://") || lower_from.starts_with("/vsicurl/https://");
    let to_http = lower_to.starts_with("http://") || lower_to.starts_with("/vsicurl/http://");
    if from_https && to_http {
        return Err(forbidden(to_uri));
    }
    Ok(())
}

/// Filesystem-component containment: `path` equals `root` or lies beneath it. Unlike URI prefix
/// matching, `?` and `#` are ordinary filename characters and never act as boundaries.
fn local_root_contains(root: &str, path: &str) -> bool {
    let root = strip_file_scheme(root);
    if root.is_empty() || path.bytes().any(|b| b <= 0x1f || b == 0x7f) {
        return false;
    }
    match path.strip_prefix(root) {
        Some(rest) => rest.is_empty() || root.ends_with('/') || rest.starts_with('/'),
        None => false,
    }
}

fn strip_file_scheme(uri: &str) -> &str {
    let t = uri.trim();
    if t.get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("file://"))
    {
        let rest = &t[7..];
        // `file://localhost/x` and `file:///x` both name `/x`.
        return match rest.find('/') {
            Some(i) => &rest[i..],
            None => rest,
        };
    }
    t
}

/// Extract the host of an `http(s)://` (or `/vsicurl/http(s)://`) URI, lowercased, with userinfo,
/// port and IPv6 brackets removed. Returns `None` for other schemes.
fn http_host(uri: &str) -> Option<String> {
    let t = uri.trim();
    let t = t.strip_prefix("/vsicurl/").unwrap_or(t);
    if classify_uri_scheme(t) != Some(UriSchemeClass::Http) {
        return None;
    }
    let after = &t[t.find("://")? + 3..];
    let authority = after.split(['/', '?', '#', '\\']).next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        rest.split(']').next().unwrap_or(rest)
    } else {
        host_port.split(':').next().unwrap_or(host_port)
    };
    Some(host.trim_end_matches('.').to_ascii_lowercase())
}

/// Whether `uri` is an HTTP(S) URI whose host names a non-public endpoint: a private-network IP
/// literal (see [`is_private_network_addr`]), `localhost` / `*.localhost`, or a well-known cloud
/// metadata hostname. Object-store URIs (`s3://bucket`) name buckets, not hosts, and return `false`.
pub fn targets_private_network(uri: &str) -> bool {
    let Some(host) = http_host(uri) else {
        return false;
    };
    let host = percent_decode_host(&host);
    let host = host.trim_end_matches('.');
    if host.is_empty()
        || host == "localhost"
        || host.ends_with(".localhost")
        || host == "metadata"
        || host == "metadata.google.internal"
        || host == "instance-data"
    {
        return true;
    }
    if let Ok(v6) = host.parse::<Ipv6Addr>() {
        return is_private_network_addr(IpAddr::V6(v6));
    }
    match parse_whatwg_ipv4(host) {
        Some(v4) => is_private_network_addr(IpAddr::V4(v4)),
        None => false,
    }
}

fn percent_decode_host(host: &str) -> String {
    if !host.contains('%') {
        return host.to_string();
    }
    let b = host.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && let Some(hex) = host.get(i + 1..i + 3)
            && let Ok(v) = u8::from_str_radix(hex, 16)
        {
            out.push(v);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_ascii_lowercase()
}

/// Parse an IPv4 host the way WHATWG URL parsers (browsers, `reqwest`/`url`) do: one to four
/// dot-separated parts, each decimal, `0x` hex, or `0`-prefixed octal, with the last part filling
/// the remaining bytes (`127.1`, `2130706433`, `0x7f.1`).
fn parse_whatwg_ipv4(host: &str) -> Option<Ipv4Addr> {
    let parts: Vec<&str> = host.split('.').collect();
    if parts.is_empty() || parts.len() > 4 {
        return None;
    }
    let mut nums = Vec::with_capacity(parts.len());
    for p in &parts {
        nums.push(parse_ipv4_number(p)?);
    }
    let (last, init) = nums.split_last()?;
    if init.iter().any(|&n| n > 255) {
        return None;
    }
    let remaining_bits = 8 * (4 - init.len() as u32);
    if remaining_bits < 64 && *last >= (1u64 << remaining_bits) {
        return None;
    }
    let mut addr: u64 = *last;
    for (i, &n) in init.iter().enumerate() {
        addr |= n << (8 * (3 - i as u32));
    }
    u32::try_from(addr).ok().map(Ipv4Addr::from)
}

fn parse_ipv4_number(part: &str) -> Option<u64> {
    if part.is_empty() {
        return None;
    }
    let (digits, radix) =
        if let Some(h) = part.strip_prefix("0x").or_else(|| part.strip_prefix("0X")) {
            (h, 16)
        } else if part.len() > 1 && part.starts_with('0') {
            (&part[1..], 8)
        } else {
            (part, 10)
        };
    if digits.is_empty() {
        return Some(0);
    }
    if digits.len() > 20 {
        return None;
    }
    u64::from_str_radix(digits, radix).ok()
}

/// Whether `addr` is not a public unicast address: unspecified, loopback, private (RFC 1918 /
/// unique-local), link-local (including the `169.254.169.254` cloud metadata endpoint), CGNAT
/// (`100.64.0.0/10`), multicast, broadcast, or reserved. IPv4-mapped / -compatible IPv6
/// addresses are checked as IPv4.
///
/// Network adapters should apply this to every *resolved* address before connecting.
pub fn is_private_network_addr(addr: IpAddr) -> bool {
    match addr {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_unspecified()
                || v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_multicast()
                || v4.is_broadcast()
                || o[0] == 0
                || (o[0] == 100 && (o[1] & 0xc0) == 64)
                || o[0] >= 240
                || (o[0] == 192 && o[1] == 0 && o[2] == 0)
        }
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_private_network_addr(IpAddr::V4(v4));
            }
            let seg = v6.segments();
            // IPv4-compatible (deprecated) `::a.b.c.d`.
            if seg[..6].iter().all(|&s| s == 0) && !v6.is_unspecified() && !v6.is_loopback() {
                let v4 = Ipv4Addr::new(
                    (seg[6] >> 8) as u8,
                    seg[6] as u8,
                    (seg[7] >> 8) as u8,
                    seg[7] as u8,
                );
                return is_private_network_addr(IpAddr::V4(v4));
            }
            v6.is_unspecified()
                || v6.is_loopback()
                || v6.is_multicast()
                || (seg[0] & 0xfe00) == 0xfc00
                || (seg[0] & 0xffc0) == 0xfe80
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_check_rejects_control_and_remote_to_local() {
        assert!(check_origin(false, "").is_err());
        assert!(check_origin(false, "a\nb").is_err());
        assert!(check_origin(true, "/etc/passwd").is_err());
        assert!(check_origin(true, "file:///etc/passwd").is_err());
        assert!(check_origin(true, "ftp://x/y").is_err());
        assert!(check_origin(true, "s3://bucket/k").is_ok());
        assert!(check_origin(false, "/data/a.nc").is_ok());
    }

    #[test]
    fn private_network_hosts_are_denied_by_default() {
        let cfg = VirtualStoreConfig::default();
        for uri in [
            "http://127.0.0.1/x",
            "http://127.1/x",
            "http://2130706433/x",
            "http://0x7f000001/x",
            "http://0177.0.0.1/x",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/x",
            "http://172.16.5.4:8080/x",
            "http://192.168.0.1/x",
            "http://100.64.0.1/x",
            "http://0.0.0.0/x",
            "http://[::1]/x",
            "http://[::ffff:127.0.0.1]/x",
            "http://[fd00::1]/x",
            "http://[fe80::1]/x",
            "http://localhost:9000/x",
            "http://foo.localhost/x",
            "http://LOCALHOST./x",
            "http://user:pw@127.0.0.1/x",
            "http://metadata.google.internal/computeMetadata/v1/",
            "/vsicurl/http://127.0.0.1/x",
        ] {
            assert!(authorize_endpoint(&cfg, true, uri).is_err(), "{uri}");
            assert!(authorize_endpoint(&cfg, false, uri).is_err(), "{uri}");
        }
        for uri in [
            "https://data.example.com/a.nc",
            "http://8.8.8.8/x",
            "http://[2001:4860::8888]/x",
            "s3://localhost/key",
            "https://127.example.com/x",
        ] {
            assert!(authorize_endpoint(&cfg, true, uri).is_ok(), "{uri}");
        }
    }

    #[test]
    fn explicit_allowlist_or_opt_out_permits_private_hosts() {
        let cfg =
            VirtualStoreConfig::default().with_allowed_url_prefixes(["http://127.0.0.1:9000/"]);
        assert!(authorize_endpoint(&cfg, true, "http://127.0.0.1:9000/a").is_ok());
        assert!(authorize_endpoint(&cfg, true, "http://127.0.0.1:9001/a").is_err());
        let cfg = VirtualStoreConfig::default().with_deny_private_network_targets(false);
        assert!(authorize_endpoint(&cfg, true, "http://127.0.0.1/a").is_ok());
    }

    #[test]
    fn local_targets_are_confined() {
        let cfg = VirtualStoreConfig::default();
        assert!(authorize_endpoint(&cfg, false, "../../etc/passwd").is_err());
        assert!(authorize_endpoint(&cfg, false, "/data/%2e%2e/etc").is_err());
        assert!(authorize_endpoint(&cfg, false, "data/a.nc").is_ok());
        let cfg = VirtualStoreConfig::default().with_local_target_roots(["/data/"]);
        assert!(authorize_endpoint(&cfg, false, "/data/a.nc").is_ok());
        assert!(authorize_endpoint(&cfg, false, "file:///data/a.nc").is_ok());
        assert!(authorize_endpoint(&cfg, false, "/etc/passwd").is_err());
        assert!(authorize_endpoint(&cfg, false, "file:///etc/passwd").is_err());
        assert!(authorize_endpoint(&cfg, false, "/database/x").is_err());
    }

    #[test]
    fn redirects_are_authorized_per_hop() {
        let cfg = VirtualStoreConfig::default();
        let from = "https://data.example.com/a";
        assert!(authorize_redirect(&cfg, from, "https://cdn.example.com/a").is_ok());
        assert!(authorize_redirect(&cfg, from, "http://cdn.example.com/a").is_err());
        assert!(authorize_redirect(&cfg, from, "http://169.254.169.254/").is_err());
        assert!(authorize_redirect(&cfg, from, "file:///etc/passwd").is_err());
        let cfg = cfg.with_allowed_url_prefixes(["https://data.example.com/"]);
        assert!(authorize_redirect(&cfg, from, "https://evil.example.net/a").is_err());
    }

    #[test]
    fn whatwg_ipv4_forms() {
        assert_eq!(
            parse_whatwg_ipv4("127.1"),
            Some(Ipv4Addr::new(127, 0, 0, 1))
        );
        assert_eq!(
            parse_whatwg_ipv4("0x7f.0.0.1"),
            Some(Ipv4Addr::new(127, 0, 0, 1))
        );
        assert_eq!(parse_whatwg_ipv4("4294967296"), None);
        assert_eq!(parse_whatwg_ipv4("example"), None);
        assert_eq!(parse_whatwg_ipv4("1.2.3.4.5"), None);
    }
}
