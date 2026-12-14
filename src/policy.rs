//! Endpoint authorization for external (virtual chunk) targets.
//!
//! The crate performs no I/O, so it cannot see DNS answers or HTTP redirects. What it *can* do is
//! classify every target a manifest resolves to and refuse the dangerous ones before any backend
//! read is issued. One [`EndpointPolicy`] does this for every store, and the only way to obtain
//! the [`AuthorizedUri`] that [`Store::get_external`](crate::Store::get_external) requires is
//! [`EndpointPolicy::authorize`]: skipping the check does not compile.
//!
//! - **Origin.** A store whose [`Origin`] is [`Remote`](Origin::Remote) never resolves targets
//!   to local paths, `file://`, or unknown schemes.
//! - **Remote targets** ([`RemoteTargets`]): by default ([`PublicOnly`](RemoteTargets::PublicOnly))
//!   a target naming a loopback / private / link-local / CGNAT / multicast / unspecified IP
//!   literal (in any IPv4 spelling a WHATWG URL parser accepts), `localhost`, or a cloud metadata
//!   hostname is refused. [`Prefixes`](RemoteTargets::Prefixes) is an explicit allowlist matched
//!   at clean boundaries; a match authorizes the endpoint even if it is private.
//! - **Local targets** ([`LocalTargets`]): refused by default. When allowed, they must be free of
//!   `..` segments, control characters and percent-encoded separators, and may be confined to
//!   filesystem roots.
//!
//! Adapters that perform network I/O remain responsible for what only they can observe: validate
//! the *resolved* address of every connection with [`is_private_network_addr`] (DNS rebinding),
//! and either disable redirect following or authorize every hop with
//! [`EndpointPolicy::authorize_redirect`].

use std::borrow::{Borrow, Cow};
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::Arc;

use crate::error::Error;
use crate::store::Origin;
use crate::text::has_encoded_traversal_or_control;
use crate::uri::{UriSchemeClass, classify_uri_scheme, is_remote_uri};

fn has_control(s: &str) -> bool {
    s.bytes().any(|b| b <= 0x1f || b == 0x7f)
}

/// A validated remote URL prefix for [`RemoteTargets::Prefixes`] allowlists.
///
/// Must start with a recognized remote scheme (`http://`, `https://`, `s3://`, `gs://`, `az://`,
/// `abfs://`, `abfss://`, `/vsicurl/http(s)://`, `/vsis3/`, `/vsigs/`, `/vsiaz/`). For local
/// filesystem paths, use [`LocalTargets::Under`] instead.
///
/// Matching is boundary-aware: `s3://bucket` matches `s3://bucket/a.nc` but never
/// `s3://bucket-other/a.nc`, and targets with control characters, `..` segments, backslashes, or
/// percent-encoded traversal never match.
///
/// ```
/// use zarr_virtual::UrlPrefix;
///
/// let p = UrlPrefix::new("s3://bucket").unwrap();
/// assert!(p.matches("s3://bucket/a.nc"));
/// assert!(!p.matches("s3://bucket-other/a.nc"));
/// assert!(!p.matches("s3://bucket/%2e%2e/secret"));
/// assert!(UrlPrefix::new("").is_err());
/// assert!(UrlPrefix::new("/data").is_err()); // local paths belong in LocalTargets::Under
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UrlPrefix(String);

impl UrlPrefix {
    /// Validate `prefix`: non-empty after trimming, no control characters, and starting with a
    /// remote URI scheme (`http(s)://`, `s3://`, `gs://`, `az://`, `abfs(s)://`, or `/vsi*`).
    ///
    /// Local filesystem paths and `file://` URIs are rejected with
    /// [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) because
    /// [`RemoteTargets::Prefixes`] only matches remote targets; configure local paths via
    /// [`LocalTargets::Under`].
    pub fn new(prefix: impl Into<String>) -> Result<Self, Error> {
        let prefix = prefix.into();
        if prefix.trim().is_empty() || has_control(&prefix) {
            return Err(Error::invalid_input(format!(
                "invalid URL prefix {prefix:?}: must be non-empty without control characters"
            )));
        }
        if !is_remote_uri(&prefix) {
            return Err(Error::invalid_input(format!(
                "invalid remote URL prefix {prefix:?}: must start with a remote scheme (http://, https://, s3://, gs://, az://, abfs(s)://, or /vsi*); use LocalTargets::Under for local paths"
            )));
        }
        Ok(Self(prefix))
    }

    /// The prefix text.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Whether `uri` lies under this prefix at a clean boundary (exact match, the prefix ends
    /// with `/`, or the next character of `uri` is `/`, `?` or `#`).
    pub fn matches(&self, uri: &str) -> bool {
        uri_prefix_matches(&self.0, uri)
    }
}

impl fmt::Display for UrlPrefix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::str::FromStr for UrlPrefix {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        Self::new(s)
    }
}

impl AsRef<str> for UrlPrefix {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for UrlPrefix {
    #[inline]
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl TryFrom<&str> for UrlPrefix {
    type Error = Error;
    fn try_from(s: &str) -> Result<Self, Error> {
        Self::new(s)
    }
}

impl TryFrom<String> for UrlPrefix {
    type Error = Error;
    fn try_from(s: String) -> Result<Self, Error> {
        Self::new(s)
    }
}

/// Boundary-aware allowlist prefix match (see [`UrlPrefix::matches`]).
pub(crate) fn uri_prefix_matches(prefix: &str, uri: &str) -> bool {
    if prefix.is_empty() || has_control(uri) {
        return false;
    }
    let inner = uri.strip_prefix("/vsicurl/").unwrap_or(uri);
    let is_http = starts_with_ignore_ascii_case(inner, "http://")
        || starts_with_ignore_ascii_case(inner, "https://");
    let inspect = if is_http {
        uri.split(['?', '#']).next().unwrap_or(uri)
    } else {
        uri
    };
    if has_encoded_traversal_or_control(inspect, true) {
        return false;
    }
    match uri.strip_prefix(prefix) {
        Some(rest) => {
            rest.is_empty()
                || prefix.ends_with('/')
                || rest.starts_with('/')
                || rest.starts_with('?')
                || rest.starts_with('#')
        }
        None => false,
    }
}

pub(crate) fn matches_any(prefixes: &[UrlPrefix], uri: &str) -> bool {
    prefixes.iter().any(|p| p.matches(uri))
}

/// Which remote (`http(s)://`, object-store, `/vsi*`) targets a manifest may name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum RemoteTargets {
    /// Any remote target except private-network endpoints (the default).
    #[default]
    PublicOnly,
    /// Any remote target, including private-network endpoints.
    Unrestricted,
    /// Only targets under one of these prefixes.
    ///
    /// **Security note:** a matching prefix is treated as explicit operator authorization, so it
    /// bypasses [`PublicOnly`](Self::PublicOnly) private-network checks and permits plain `http://`
    /// prefixes if you include them. An empty list refuses every remote target. Local paths and
    /// `file://` URIs are controlled separately by [`LocalTargets`].
    Prefixes(Vec<UrlPrefix>),
}

impl RemoteTargets {
    /// Build [`Self::Prefixes`] by validating every prefix string with [`UrlPrefix::new`].
    pub fn prefixes<I, S>(prefixes: I) -> Result<Self, Error>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        prefixes
            .into_iter()
            .map(UrlPrefix::new)
            .collect::<Result<Vec<_>, _>>()
            .map(Self::Prefixes)
    }
}

/// Which local targets (paths, `file://`, unknown schemes) a manifest read from a
/// [`Origin::Local`] store may name. Remote-origin stores never reach local targets.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum LocalTargets {
    /// No local target (the default).
    #[default]
    Forbidden,
    /// Any traversal-free local path.
    AnyPath,
    /// Traversal-free paths under one of these filesystem roots, matched at component
    /// boundaries (`/data` contains `/data/a.nc` but not `/database`).
    Under(Vec<String>),
}

impl LocalTargets {
    /// Build [`Self::Under`] from any iterable of path roots.
    pub fn under<I, S>(roots: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::Under(roots.into_iter().map(Into::into).collect())
    }
}

/// Proof that a target passed an [`EndpointPolicy`]. Only [`EndpointPolicy::authorize`] and
/// [`EndpointPolicy::authorize_redirect`] create one (so it deliberately does not implement
/// `FromStr` or `TryFrom`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AuthorizedUri(Arc<str>);

impl AuthorizedUri {
    /// The authorized target.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Borrow the underlying shared string so internal re-authorization avoids reallocating.
    #[inline]
    pub(crate) fn as_arc(&self) -> &Arc<str> {
        &self.0
    }
}

impl AsRef<str> for AuthorizedUri {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for AuthorizedUri {
    #[inline]
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for AuthorizedUri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// The one rule set every store applies to external targets (see the [module docs](self)).
///
/// The default is [`RemoteTargets::PublicOnly`] with [`LocalTargets::Forbidden`].
///
/// ```
/// use zarr_virtual::{EndpointPolicy, LocalTargets, Origin, RemoteTargets, UrlPrefix};
///
/// let policy = EndpointPolicy::default();
/// assert!(policy.authorize(Origin::Remote, "https://data.example.com/a.nc").is_ok());
/// assert!(policy.authorize(Origin::Remote, "/etc/passwd").is_err());
/// assert!(policy.authorize(Origin::Remote, "http://169.254.169.254/latest/meta-data").is_err());
/// assert!(policy.authorize(Origin::Local, "/data/a.nc").is_err()); // local targets: opt in
///
/// let policy = EndpointPolicy::default()
///     .remote_targets(RemoteTargets::Prefixes(vec![UrlPrefix::new("s3://my-bucket/").unwrap()]))
///     .local_targets(LocalTargets::Under(vec!["/data".into()]));
/// assert!(policy.authorize(Origin::Local, "/data/a.nc").is_ok());
/// assert!(policy.authorize(Origin::Local, "s3://other/a.nc").is_err());
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EndpointPolicy {
    remote: RemoteTargets,
    local: LocalTargets,
}

impl EndpointPolicy {
    /// Convenience constructor starting from [`Self::default`] (`LocalTargets::Forbidden`) with
    /// [`RemoteTargets::Prefixes`] validated from `prefixes`.
    ///
    /// ```
    /// use zarr_virtual::{EndpointPolicy, Origin};
    ///
    /// let policy = EndpointPolicy::allow_prefixes(["s3://my-bucket/"]).unwrap();
    /// assert!(policy.authorize(Origin::Remote, "s3://my-bucket/a.nc").is_ok());
    /// assert!(policy.authorize(Origin::Remote, "s3://other/a.nc").is_err());
    /// ```
    pub fn allow_prefixes<I, S>(prefixes: I) -> Result<Self, Error>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Ok(Self::default().remote_targets(RemoteTargets::prefixes(prefixes)?))
    }

    /// Convenience constructor starting from [`Self::default`] (`RemoteTargets::PublicOnly`) with
    /// [`LocalTargets::Under`] populated from `roots`.
    ///
    /// ```
    /// use zarr_virtual::{EndpointPolicy, Origin};
    ///
    /// let policy = EndpointPolicy::allow_local_under(["/data"]);
    /// assert!(policy.authorize(Origin::Local, "/data/a.nc").is_ok());
    /// assert!(policy.authorize(Origin::Local, "/etc/passwd").is_err());
    /// ```
    pub fn allow_local_under<I, S>(roots: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::default().local_targets(LocalTargets::under(roots))
    }

    /// Replace the remote-target rule.
    #[must_use]
    pub fn remote_targets(mut self, targets: RemoteTargets) -> Self {
        self.remote = targets;
        self
    }

    /// Replace the local-target rule.
    #[must_use]
    pub fn local_targets(mut self, targets: LocalTargets) -> Self {
        self.local = targets;
        self
    }

    /// The remote-target rule.
    #[inline]
    pub fn remote(&self) -> &RemoteTargets {
        &self.remote
    }

    /// The local-target rule.
    #[inline]
    pub fn local(&self) -> &LocalTargets {
        &self.local
    }

    fn check_allowed(&self, origin: Origin, uri: &str) -> Result<(), Error> {
        if uri.trim().is_empty() || has_control(uri) {
            return Err(Error::forbidden(
                uri,
                "target URI is empty or contains control characters",
            ));
        }
        if is_remote_uri(uri) {
            match &self.remote {
                RemoteTargets::Prefixes(prefixes) => {
                    if matches_any(prefixes, uri) {
                        Ok(())
                    } else if prefixes.is_empty() {
                        Err(Error::forbidden(
                            uri,
                            "remote target refused: RemoteTargets::Prefixes allowlist is empty",
                        ))
                    } else {
                        Err(Error::forbidden(
                            uri,
                            "remote target does not match any allowed prefix in RemoteTargets::Prefixes",
                        ))
                    }
                }
                RemoteTargets::PublicOnly => {
                    if targets_private_network(uri) {
                        Err(Error::forbidden(
                            uri,
                            "remote target refused: private, loopback, or metadata network host is blocked by RemoteTargets::PublicOnly",
                        ))
                    } else {
                        Ok(())
                    }
                }
                RemoteTargets::Unrestricted => Ok(()),
            }
        } else {
            if origin != Origin::Local {
                return Err(Error::forbidden(
                    uri,
                    "local target refused: remote-origin stores cannot access local paths or file:// URIs",
                ));
            }
            if has_encoded_traversal_or_control(uri, false) {
                return Err(Error::forbidden(
                    uri,
                    "local target refused: path contains traversal segments or encoded path separators",
                ));
            }
            match &self.local {
                LocalTargets::Forbidden => Err(Error::forbidden(
                    uri,
                    "local target refused: local targets are disabled by LocalTargets::Forbidden",
                )),
                LocalTargets::AnyPath => {
                    local_file_path(uri).ok_or_else(|| {
                        Error::forbidden(
                            uri,
                            "local target refused: file:// URI specifies a non-local host",
                        )
                    })?;
                    Ok(())
                }
                LocalTargets::Under(roots) => {
                    let Some(path) = local_file_path(uri) else {
                        return Err(Error::forbidden(
                            uri,
                            "local target refused: file:// URI specifies a non-local host",
                        ));
                    };
                    if roots.iter().any(|root| local_root_contains(root, path)) {
                        Ok(())
                    } else if roots.is_empty() {
                        Err(Error::forbidden(
                            uri,
                            "local target refused: LocalTargets::Under root list is empty",
                        ))
                    } else {
                        Err(Error::forbidden(
                            uri,
                            "local target refused: path is outside the roots allowed by LocalTargets::Under",
                        ))
                    }
                }
            }
        }
    }

    /// Authorize `uri`, resolved from a manifest read through a store of the given `origin`.
    /// Returns [`ErrorKind::Forbidden`](crate::ErrorKind::Forbidden) on refusal; never performs
    /// I/O.
    pub fn authorize(&self, origin: Origin, uri: &str) -> Result<AuthorizedUri, Error> {
        self.check_allowed(origin, uri)?;
        Ok(AuthorizedUri(Arc::from(uri)))
    }

    /// Zero-allocation authorization for an already-interned `Arc<str>`.
    pub(crate) fn authorize_arc(
        &self,
        origin: Origin,
        uri: Arc<str>,
    ) -> Result<AuthorizedUri, Error> {
        self.check_allowed(origin, &uri)?;
        Ok(AuthorizedUri(uri))
    }

    /// Authorize an HTTP redirect from `from` to `to` for an adapter that follows redirects.
    ///
    /// The target is treated as remote-origin (it may never land on a local path), must pass
    /// [`Self::authorize`], and may not downgrade `https` to `http`.
    pub fn authorize_redirect(
        &self,
        from: &AuthorizedUri,
        to: &str,
    ) -> Result<AuthorizedUri, Error> {
        let authorized = self.authorize(Origin::Remote, to)?;
        let from_trimmed = from.as_str().trim();
        let to_trimmed = to.trim();
        let from_https = starts_with_ignore_ascii_case(from_trimmed, "https://")
            || starts_with_ignore_ascii_case(from_trimmed, "/vsicurl/https://");
        let to_http = starts_with_ignore_ascii_case(to_trimmed, "http://")
            || starts_with_ignore_ascii_case(to_trimmed, "/vsicurl/http://");
        if from_https && to_http {
            return Err(Error::forbidden(
                to,
                "redirect refused: downgrading from https to http is not allowed",
            ));
        }
        Ok(authorized)
    }
}

/// Filesystem-component containment: `path` equals `root` or lies beneath it. Unlike URI prefix
/// matching, `?` and `#` are ordinary filename characters and never act as boundaries.
fn local_root_contains(root: &str, path: &str) -> bool {
    let Some(root) = local_file_path(root) else {
        return false;
    };
    if root.is_empty() || path.bytes().any(|b| b <= 0x1f || b == 0x7f) {
        return false;
    }
    match path.strip_prefix(root) {
        Some(rest) => rest.is_empty() || root.ends_with('/') || rest.starts_with('/'),
        None => false,
    }
}

/// Extract the local filesystem path from `uri`.
///
/// For `file://` URIs (case-insensitive), RFC 8089 permits only an empty authority (`file:///x`)
/// or `localhost` (`file://localhost/x`, case-insensitive). Any other host (e.g.
/// `file://attacker.example/data/x`) is non-local and returns `None`.
fn local_file_path(uri: &str) -> Option<&str> {
    let t = uri.trim();
    if t.get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("file://"))
    {
        let rest = &t[7..];
        let (host, path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, ""),
        };
        if !host.is_empty() && !host.eq_ignore_ascii_case("localhost") {
            return None;
        }
        return Some(path);
    }
    Some(t)
}

/// Extract the raw host slice of an `http(s)://` (or `/vsicurl/http(s)://`) URI, with userinfo,
/// port, IPv6 brackets and trailing dots removed, plus whether the host was bracketed (`[...]`).
/// Returns `None` for other schemes.
fn http_host_raw(uri: &str) -> Option<(&str, bool)> {
    let t = uri.trim();
    let t = t.strip_prefix("/vsicurl/").unwrap_or(t);
    if classify_uri_scheme(t) != Some(UriSchemeClass::Http) {
        return None;
    }
    let after = &t[t.find("://")? + 3..];
    let authority = after.split(['/', '?', '#', '\\']).next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let (host, bracketed) = if let Some(rest) = host_port.strip_prefix('[') {
        (rest.split(']').next().unwrap_or(rest), true)
    } else {
        (host_port.split(':').next().unwrap_or(host_port), false)
    };
    Some((host.trim_end_matches('.'), bracketed))
}

fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len() && s.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

fn ends_with_ignore_ascii_case(s: &str, suffix: &str) -> bool {
    s.len() >= suffix.len()
        && s.as_bytes()[s.len() - suffix.len()..].eq_ignore_ascii_case(suffix.as_bytes())
}

/// Whether `uri` is an HTTP(S) URI whose host names a non-public endpoint: a private-network IP
/// literal (see [`is_private_network_addr`]), `localhost` / `*.localhost`, or a well-known cloud
/// metadata hostname. Object-store URIs (`s3://bucket`) name buckets, not hosts, and return `false`.
fn targets_private_network(uri: &str) -> bool {
    let Some((raw_host, bracketed)) = http_host_raw(uri) else {
        return false;
    };
    // For bracketed IPv6 literals, strip any `%<zone>` BEFORE percent-decoding so a zone ID
    // starting with two hex digits (e.g. `[::1%67]` or `[::1%3a8.8.8.8]`) cannot be decoded into
    // the address text and bypass private-network blocking. Fail closed if a bracketed host does
    // not parse as an IPv6 address.
    if bracketed {
        let v6_raw = raw_host.split('%').next().unwrap_or(raw_host);
        return match v6_raw.parse::<Ipv6Addr>() {
            Ok(v6) => is_private_network_addr(IpAddr::V6(v6)),
            Err(_) => true,
        };
    }
    let decoded = percent_decode_host(raw_host);
    let host = decoded.trim_end_matches('.');
    // Non-ASCII hosts (ideographic full stops, circled/fullwidth letters, ...) are normalised by
    // IDNA in URL parsers into ASCII hosts that may be private; fail closed. Callers needing an
    // IDN must pass ASCII punycode.
    if host.is_empty()
        || !host.is_ascii()
        || has_control(host)
        || host.eq_ignore_ascii_case("localhost")
        || ends_with_ignore_ascii_case(host, ".localhost")
        || host.eq_ignore_ascii_case("metadata")
        || host.eq_ignore_ascii_case("metadata.google.internal")
        || host.eq_ignore_ascii_case("instance-data")
    {
        return true;
    }
    let v6_cand = host.split('%').next().unwrap_or(host);
    if let Ok(v6) = v6_cand.parse::<Ipv6Addr>() {
        return is_private_network_addr(IpAddr::V6(v6));
    }
    match parse_whatwg_ipv4(host) {
        Some(v4) => is_private_network_addr(IpAddr::V4(v4)),
        None => false,
    }
}

fn percent_decode_host(host: &str) -> Cow<'_, str> {
    if !host.as_bytes().contains(&b'%') {
        return Cow::Borrowed(host);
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
    Cow::Owned(String::from_utf8_lossy(&out).to_ascii_lowercase())
}

/// Parse an IPv4 host the way WHATWG URL parsers (browsers, `reqwest`/`url`) do: one to four
/// dot-separated parts, each decimal, `0x` hex, or `0`-prefixed octal, with the last part filling
/// the remaining bytes (`127.1`, `2130706433`, `0x7f.1`).
fn parse_whatwg_ipv4(host: &str) -> Option<Ipv4Addr> {
    let mut nums = [0u64; 4];
    let mut count = 0usize;
    for part in host.split('.') {
        if count >= 4 {
            return None;
        }
        nums[count] = parse_ipv4_number(part)?;
        count += 1;
    }
    if count == 0 {
        return None;
    }
    let init = &nums[..count - 1];
    let last = nums[count - 1];
    if init.iter().any(|&n| n > 255) {
        return None;
    }
    let remaining_bits = 8 * (4 - init.len() as u32);
    if remaining_bits < 64 && last >= (1u64 << remaining_bits) {
        return None;
    }
    let mut addr: u64 = last;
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
    // Leading zeros carry no value; strip them so padding cannot dodge the length cap.
    let digits = digits.trim_start_matches('0');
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
                || (o[0] == 192 && o[1] == 0 && o[2] == 2)
                || (o[0] == 198 && (o[1] & 0xfe) == 18)
                || (o[0] == 198 && o[1] == 51 && o[2] == 100)
                || (o[0] == 203 && o[1] == 0 && o[2] == 113)
        }
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_private_network_addr(IpAddr::V4(v4));
            }
            let seg = v6.segments();
            let v4_from_pair = |hi: u16, lo: u16| {
                Ipv4Addr::new((hi >> 8) as u8, hi as u8, (lo >> 8) as u8, lo as u8)
            };
            // IPv4-compatible (deprecated `::a.b.c.d`), SIIT IPv4-translated (`::ffff:0:a.b.c.d`),
            // and NAT64 well-known prefix (`64:ff9b::a.b.c.d`, RFC 6052).
            if (seg[..6].iter().all(|&s| s == 0) && !v6.is_unspecified() && !v6.is_loopback())
                || (seg[..4] == [0, 0, 0, 0] && seg[4] == 0xffff && seg[5] == 0)
                || seg[..6] == [0x0064, 0xff9b, 0, 0, 0, 0]
            {
                return is_private_network_addr(IpAddr::V4(v4_from_pair(seg[6], seg[7])));
            }
            // 6to4 (`2002::/16`, RFC 3056) embeds an IPv4 address in segments 1..=2.
            if seg[0] == 0x2002 {
                return is_private_network_addr(IpAddr::V4(v4_from_pair(seg[1], seg[2])));
            }
            v6.is_unspecified()
                || v6.is_loopback()
                || v6.is_multicast()
                || (seg[0] & 0xfe00) == 0xfc00
                || (seg[0] & 0xffc0) == 0xfe80
                || (seg[0] == 0x0064 && seg[1] == 0xff9b && seg[2] == 0x0001)
                || seg[..4] == [0x0100, 0, 0, 0]
                || (seg[0] == 0x2001 && seg[1] == 0x0db8)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn allow(prefixes: &[&str]) -> RemoteTargets {
        RemoteTargets::Prefixes(
            prefixes
                .iter()
                .map(|p| UrlPrefix::new(*p).unwrap())
                .collect(),
        )
    }

    fn any_local() -> EndpointPolicy {
        EndpointPolicy::default().local_targets(LocalTargets::AnyPath)
    }

    #[test]
    fn origin_rules_reject_control_and_remote_to_local() {
        let p = any_local();
        assert!(p.authorize(Origin::Local, "").is_err());
        assert!(p.authorize(Origin::Local, "a\nb").is_err());
        assert!(p.authorize(Origin::Remote, "/etc/passwd").is_err());
        assert!(p.authorize(Origin::Remote, "file:///etc/passwd").is_err());
        assert!(p.authorize(Origin::Remote, "ftp://x/y").is_err());
        assert!(p.authorize(Origin::Remote, "s3://bucket/k").is_ok());
        assert!(p.authorize(Origin::Local, "/data/a.nc").is_ok());
        assert_eq!(
            p.authorize(Origin::Local, "/data/a.nc").unwrap().as_str(),
            "/data/a.nc"
        );
    }

    #[test]
    fn non_ascii_and_padded_hosts_cannot_smuggle_private_targets() {
        let p = EndpointPolicy::default();
        for uri in [
            "http://169\u{3002}254\u{3002}169\u{3002}254/x",
            "http://0x000000000000000000000a9fea9fe/x",
            "http://127%E3%80%820.0.1/x",
            "http://\u{24DB}ocalhost/x",
            "http://0000000000000000000000000000251.254.169.254/x",
        ] {
            assert!(p.authorize(Origin::Remote, uri).is_err(), "{uri}");
        }
        assert!(p.authorize(Origin::Remote, "http://example.com/x").is_ok());
    }

    #[test]
    fn private_network_hosts_are_denied_by_default() {
        let p = any_local();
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
            "http://%6c%6f%63%61%6c%68%6f%73%74/x",
            "http://metadata%2egoogle%2einternal/",
        ] {
            assert!(p.authorize(Origin::Remote, uri).is_err(), "{uri}");
            assert!(p.authorize(Origin::Local, uri).is_err(), "{uri}");
        }
        for uri in [
            "https://data.example.com/a.nc",
            "http://8.8.8.8/x",
            "http://[2001:4860::8888]/x",
            "s3://localhost/key",
            "https://127.example.com/x",
        ] {
            assert!(p.authorize(Origin::Remote, uri).is_ok(), "{uri}");
        }
    }

    #[test]
    fn explicit_allowlist_or_unrestricted_permits_private_hosts() {
        let p = EndpointPolicy::default().remote_targets(allow(&["http://127.0.0.1:9000/"]));
        assert!(
            p.authorize(Origin::Remote, "http://127.0.0.1:9000/a")
                .is_ok()
        );
        assert!(
            p.authorize(Origin::Remote, "http://127.0.0.1:9001/a")
                .is_err()
        );
        assert!(
            p.authorize(Origin::Remote, "https://data.example.com/a")
                .is_err()
        );
        let p = EndpointPolicy::default().remote_targets(RemoteTargets::Unrestricted);
        assert!(p.authorize(Origin::Remote, "http://127.0.0.1/a").is_ok());
        let p = EndpointPolicy::default().remote_targets(RemoteTargets::Prefixes(Vec::new()));
        assert!(
            p.authorize(Origin::Remote, "https://data.example.com/a")
                .is_err()
        );
    }

    #[test]
    fn local_targets_are_forbidden_by_default_and_confined_when_allowed() {
        let p = EndpointPolicy::default();
        assert!(p.authorize(Origin::Local, "data/a.nc").is_err());
        let p = any_local();
        assert!(p.authorize(Origin::Local, "../../etc/passwd").is_err());
        assert!(p.authorize(Origin::Local, "/data/%2e%2e/etc").is_err());
        assert!(p.authorize(Origin::Local, "data/a.nc").is_ok());
        let p = EndpointPolicy::default().local_targets(LocalTargets::Under(vec!["/data/".into()]));
        assert!(p.authorize(Origin::Local, "/data/a.nc").is_ok());
        assert!(p.authorize(Origin::Local, "file:///data/a.nc").is_ok());
        assert!(
            p.authorize(Origin::Local, "file://localhost/data/a.nc")
                .is_ok()
        );
        assert!(
            p.authorize(Origin::Local, "FILE://LOCALHOST/data/a.nc")
                .is_ok()
        );
        assert!(
            p.authorize(Origin::Local, "file://attacker.example/data/a.nc")
                .is_err()
        );
        assert!(
            p.authorize(Origin::Local, "file://127.0.0.1/data/a.nc")
                .is_err()
        );
        assert!(
            any_local()
                .authorize(Origin::Local, "file://attacker.example/data/a.nc")
                .is_err()
        );
        assert!(
            any_local()
                .authorize(Origin::Local, "file://localhost/data/a.nc")
                .is_ok()
        );
        assert!(p.authorize(Origin::Local, "/etc/passwd").is_err());
        assert!(p.authorize(Origin::Local, "file:///etc/passwd").is_err());
        assert!(p.authorize(Origin::Local, "/database/x").is_err());
        // `?` and `#` are filename characters, not boundaries, for local roots.
        let p = EndpointPolicy::default().local_targets(LocalTargets::Under(vec!["/data".into()]));
        assert!(p.authorize(Origin::Local, "/data?x/secret").is_err());
        assert!(p.authorize(Origin::Local, "/data#x/secret").is_err());
        assert!(p.authorize(Origin::Local, "/data/ok").is_ok());
        // Remote allowlists reject local/schemeless prefixes at construction and never authorize
        // local paths.
        assert_eq!(
            UrlPrefix::new("/data").unwrap_err().kind(),
            crate::ErrorKind::InvalidInput
        );
        assert_eq!(
            UrlPrefix::new("file:///data").unwrap_err().kind(),
            crate::ErrorKind::InvalidInput
        );
        assert_eq!(
            UrlPrefix::new("ftp://host/data").unwrap_err().kind(),
            crate::ErrorKind::InvalidInput
        );
        let p = EndpointPolicy::default()
            .remote_targets(allow(&["https://data.example.com/"]))
            .local_targets(LocalTargets::Forbidden);
        assert!(p.authorize(Origin::Local, "/data/a.nc").is_err());
    }

    #[test]
    fn forbidden_errors_explain_the_refusal_reason() {
        let p = EndpointPolicy::default();
        let remote_local = p.authorize(Origin::Remote, "/etc/passwd").unwrap_err();
        assert!(
            remote_local.message().contains("remote-origin"),
            "{}",
            remote_local.message()
        );
        let local_disabled = p.authorize(Origin::Local, "/data/a.nc").unwrap_err();
        assert!(
            local_disabled.message().contains("LocalTargets::Forbidden"),
            "{}",
            local_disabled.message()
        );
        let ssrf = p
            .authorize(Origin::Remote, "http://169.254.169.254/latest")
            .unwrap_err();
        assert!(ssrf.message().contains("PublicOnly"), "{}", ssrf.message());
        let prefix_miss = EndpointPolicy::default()
            .remote_targets(allow(&["s3://allowed/"]))
            .authorize(Origin::Remote, "s3://other/a.nc")
            .unwrap_err();
        assert!(
            prefix_miss.message().contains("RemoteTargets::Prefixes"),
            "{}",
            prefix_miss.message()
        );
        let from = p
            .authorize(Origin::Remote, "https://data.example.com/a")
            .unwrap();
        let downgrade = p
            .authorize_redirect(&from, "http://data.example.com/a")
            .unwrap_err();
        assert!(
            downgrade.message().contains("https to http"),
            "{}",
            downgrade.message()
        );
    }

    #[test]
    fn redirects_are_authorized_per_hop() {
        let p = EndpointPolicy::default();
        let from = p
            .authorize(Origin::Remote, "https://data.example.com/a")
            .unwrap();
        assert!(
            p.authorize_redirect(&from, "https://cdn.example.com/a")
                .is_ok()
        );
        assert!(
            p.authorize_redirect(&from, "http://cdn.example.com/a")
                .is_err()
        );
        assert!(
            p.authorize_redirect(&from, "http://169.254.169.254/")
                .is_err()
        );
        assert!(p.authorize_redirect(&from, "file:///etc/passwd").is_err());
        let p = p.remote_targets(allow(&["https://data.example.com/"]));
        assert!(
            p.authorize_redirect(&from, "https://evil.example.net/a")
                .is_err()
        );
    }

    #[test]
    fn prefix_matching_enforces_boundaries_and_rejects_traversal() {
        let m = |p: &str, u: &str| UrlPrefix::new(p).unwrap().matches(u);
        assert!(m("s3://bucket", "s3://bucket"));
        assert!(m("s3://bucket", "s3://bucket/a.nc"));
        assert!(m("s3://bucket/", "s3://bucket/a.nc"));
        assert!(m("https://h/data", "https://h/data?x=1"));
        assert!(m("https://h/data", "https://h/data#f"));
        assert!(!m("s3://bucket", "s3://bucket-other/a.nc"));
        assert!(!m("s3://bucket/data", "s3://bucket/database/a.nc"));
        assert!(!m("s3://bucket/", "s3://bucket/../other/a.nc"));
        assert!(!m("s3://bucket/", "s3://bucket/%2e%2e/other"));
        assert!(!m("s3://bucket/", "s3://bucket/%252e%252e/other"));
        assert!(!m("s3://bucket/", "s3://bucket/a%2fb"));
        assert!(!m("s3://bucket/", "s3://bucket/a\\b"));
        assert!(!m("s3://bucket/", "s3://bucket/a\nb"));
        assert!(m("https://h/d/", "https://h/d/a.nc?sig=%2e%2e"));
        assert!(UrlPrefix::new("   ").is_err());
        assert!(UrlPrefix::new("s3://b\n").is_err());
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

    #[test]
    fn policy_convenience_constructors_and_string_traits() {
        use std::borrow::Borrow;
        use std::collections::HashSet;

        let p = UrlPrefix::try_from("s3://bucket/").unwrap();
        assert_eq!(p.as_ref(), "s3://bucket/");
        let borrowed: &str = p.borrow();
        assert_eq!(borrowed, "s3://bucket/");
        assert_eq!(
            UrlPrefix::try_from(String::from("s3://bucket/")).unwrap(),
            p
        );
        let mut set = HashSet::new();
        set.insert(p);
        assert!(set.contains("s3://bucket/"));

        let policy = EndpointPolicy::allow_prefixes(["s3://bucket/"]).unwrap();
        let auth = policy
            .authorize(Origin::Remote, "s3://bucket/a.nc")
            .unwrap();
        assert_eq!(auth.as_ref(), "s3://bucket/a.nc");
        let auth_borrowed: &str = auth.borrow();
        assert_eq!(auth_borrowed, "s3://bucket/a.nc");

        let local_policy = EndpointPolicy::allow_local_under(["/data"]);
        assert!(local_policy.authorize(Origin::Local, "/data/a.nc").is_ok());
        assert!(
            local_policy
                .authorize(Origin::Local, "/etc/passwd")
                .is_err()
        );
    }

    #[test]
    fn ipv6_zone_ids_embedded_private_ipv4_and_vsicurl_queries() {
        let p = EndpointPolicy::default();
        for blocked in [
            "http://[::1%25lo0]/x",
            "http://[fe80::1%25eth0]/x",
            "http://[::1%67]/x",
            "http://[fd00:ec2::254%67]/latest/meta-data",
            "/vsicurl/http://[fe80::1%67]/x",
            "http://[::1%3a8.8.8.8]/x",
            "http://[::ffff:127.0.0.1%41]/x",
            "http://[64:ff9b::169.254.169.254]/latest/meta-data",
            "http://[2002:7f00:0001::1]/x",
            "http://127.0.0.1%00.example.com/x",
        ] {
            assert!(p.authorize(Origin::Remote, blocked).is_err(), "{blocked}");
        }
        assert!(
            p.authorize(Origin::Remote, "https://[64:ff9b::8.8.8.8]/a.nc")
                .is_ok()
        );
        let vsi = UrlPrefix::new("/vsicurl/https://cdn.example.com/data").unwrap();
        assert!(vsi.matches("/vsicurl/https://cdn.example.com/data/a.nc?sig=a%2Fb"));
        assert!(!vsi.matches("/vsicurl/https://cdn.example.com/data/%2e%2e/secret?sig=a"));
    }
}
