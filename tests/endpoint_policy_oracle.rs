//! Differential oracle for `EndpointPolicy` and `is_private_network_addr`.
//!
//! References:
//! - IANA Special-Purpose Address Registry / Python 3.9.6 `ipaddress.ip_address(...).is_global`
//!   (plus multicast and RFC 6052 / 8215 / 2765 / 3056 IPv4-embedded IPv6 transition prefixes).
//! - RFC 6874 IPv6 zone identifiers (`[fe80::1%25eth0]`, `[::1%25lo0]`).
//! - GDAL `/vsicurl/http(s)://` query-string parity with plain `http(s)://` under `RemoteTargets::Prefixes`.
//!
//! Replay:
//! ```text
//! cargo test --test endpoint_policy_oracle
//! ```

use std::net::IpAddr;

use zarr_virtual::policy::is_private_network_addr;
use zarr_virtual::{EndpointPolicy, Origin, UrlPrefix};

#[test]
fn is_private_network_addr_matches_iana_and_ipv4_embedded_ipv6_oracle() {
    // (ip_str, expected_is_private_or_non_public)
    let cases: &[(&str, bool)] = &[
        // Non-public IPv4 (IANA Special-Purpose + multicast)
        ("0.0.0.0", true),
        ("0.1.2.3", true),
        ("10.0.0.1", true),
        ("100.64.0.1", true),
        ("127.0.0.1", true),
        ("169.254.169.254", true),
        ("172.16.0.1", true),
        ("192.0.0.1", true),
        ("192.0.2.1", true), // TEST-NET-1 (RFC 5737)
        ("192.168.1.1", true),
        ("198.18.0.1", true), // Benchmarking (RFC 2544)
        ("198.19.255.254", true),
        ("198.51.100.1", true), // TEST-NET-2 (RFC 5737)
        ("203.0.113.1", true),  // TEST-NET-3 (RFC 5737)
        ("224.0.0.1", true),    // Multicast
        ("240.0.0.1", true),    // Reserved
        ("255.255.255.255", true),
        // Public IPv4
        ("1.1.1.1", false),
        ("8.8.8.8", false),
        ("198.17.255.254", false),
        ("198.20.0.1", false),
        // Non-public IPv6 (IANA Special-Purpose + multicast)
        ("::", true),
        ("::1", true),
        ("::ffff:127.0.0.1", true),
        ("::ffff:169.254.169.254", true),
        ("::ffff:0:127.0.0.1", true), // SIIT IPv4-translated (RFC 2765)
        ("::ffff:0:169.254.169.254", true), // SIIT IPv4-translated
        ("64:ff9b::127.0.0.1", true), // NAT64 well-known prefix (RFC 6052)
        ("64:ff9b::169.254.169.254", true), // NAT64 well-known prefix
        ("64:ff9b::10.0.0.1", true),  // NAT64 well-known prefix
        ("64:ff9b:1::10.0.0.1", true), // NAT64 local-use prefix (RFC 8215)
        ("64:ff9b:1::8.8.8.8", true), // RFC 8215 is always local-use
        ("100::1", true),             // Discard-Only (RFC 6666)
        ("2001:db8::1", true),        // Documentation (RFC 3849)
        ("2002:7f00:0001::1", true),  // 6to4 embedding 127.0.0.1 (RFC 3056)
        ("2002:a9fe:a9fe::1", true),  // 6to4 embedding 169.254.169.254
        ("2002:0a00:0001::1", true),  // 6to4 embedding 10.0.0.1
        ("fc00::1", true),
        ("fd00::1", true),
        ("fe80::1", true),
        ("ff02::1", true),
        // Public IPv6 (including public IPv4 embedded in NAT64 / 6to4 / SIIT)
        ("2001:4860:4860::8888", false),
        ("2606:4700:4700::1111", false),
        ("64:ff9b::8.8.8.8", false),
        ("2002:0808:0808::1", false),
        ("::ffff:8.8.8.8", false),
        ("::ffff:0:8.8.8.8", false),
    ];

    let mut failures = Vec::new();
    for &(addr_str, want) in cases {
        let addr: IpAddr = addr_str.parse().unwrap();
        let got = is_private_network_addr(addr);
        if got != want {
            failures.push(format!("{addr_str}: got {got}, want {want}"));
        }
    }

    assert!(
        failures.is_empty(),
        "is_private_network_addr oracle failed {}/{} checks:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

#[test]
fn public_only_blocks_ipv6_zone_ids_embedded_private_ips_and_encoded_control_hosts() {
    let policy = EndpointPolicy::default();
    let must_block = [
        // RFC 6874 IPv6 zone identifiers
        "http://[::1%25lo0]/x",
        "http://[::1%lo0]/x",
        "http://[fe80::1%25eth0]/x",
        "http://[fe80::1%2525]/x",
        "http://[fd00::1%25eth0]:8080/x",
        "http://[::ffff:127.0.0.1%25eth0]/x",
        "/vsicurl/http://[fe80::1%25eth0]/x",
        // Embedded private IPv4 in IPv6 transition prefixes
        "http://[64:ff9b::127.0.0.1]/x",
        "http://[64:ff9b::169.254.169.254]/latest/meta-data",
        "http://[64:ff9b:1::10.0.0.1]/x",
        "http://[::ffff:0:127.0.0.1]/x",
        "http://[2002:7f00:0001::1]/x",
        "http://[2002:a9fe:a9fe::1]/x",
        // Percent-encoded NUL/control bytes in host
        "http://127.0.0.1%00.example.com/x",
        "https://data.example.com%0d%0a/x",
    ];

    let mut failures = Vec::new();
    for uri in must_block {
        if policy.authorize(Origin::Remote, uri).is_ok() {
            failures.push(format!("expected forbidden for {uri:?}, got Ok"));
        }
    }

    // Public IPv6 with zone ID on a public address? Wait: zone IDs are only meaningful for
    // non-global scopes, but a public unicast IPv6 without zone ID must remain allowed.
    let must_allow = [
        "https://[2001:4860:4860::8888]/data/a.nc",
        "https://[64:ff9b::8.8.8.8]/data/a.nc",
        "https://[2002:0808:0808::1]/data/a.nc",
        "/vsicurl/https://data.example.com/a.nc",
    ];
    for uri in must_allow {
        if let Err(e) = policy.authorize(Origin::Remote, uri) {
            failures.push(format!("expected Ok for {uri:?}, got {e}"));
        }
    }

    assert!(
        failures.is_empty(),
        "PublicOnly oracle failed {}/{} checks:\n{}",
        failures.len(),
        must_block.len() + must_allow.len(),
        failures.join("\n")
    );
}

#[test]
fn vsicurl_prefix_matches_signed_query_strings_like_https() {
    let https_prefix = UrlPrefix::new("https://cdn.example.com/data").unwrap();
    let vsi_prefix = UrlPrefix::new("/vsicurl/https://cdn.example.com/data").unwrap();

    let mut failures = Vec::new();
    // Signed query parameters containing `%2F` (base64 signature) must match for both.
    let cases = [
        (
            &https_prefix,
            "https://cdn.example.com/data/a.nc?sig=abc%2Fdef",
            true,
        ),
        (
            &vsi_prefix,
            "/vsicurl/https://cdn.example.com/data/a.nc?sig=abc%2Fdef",
            true,
        ),
        // Path traversal before `?` must still be rejected for both.
        (
            &https_prefix,
            "https://cdn.example.com/data/%2e%2e/secret?sig=abc",
            false,
        ),
        (
            &vsi_prefix,
            "/vsicurl/https://cdn.example.com/data/%2e%2e/secret?sig=abc",
            false,
        ),
    ];
    for &(prefix, uri, want) in &cases {
        let got = prefix.matches(uri);
        if got != want {
            failures.push(format!(
                "prefix {:?}.matches({uri:?}) = {got}, want {want}",
                prefix.as_str()
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "vsicurl prefix oracle failed {}/{} checks:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}
