//! Differential oracle for `resolve_target_uri` and `KerchunkStore` URI resolution.
//!
//! Independent reference: RFC 3986 Section 5.2 (`urllib.parse.urljoin`, Python 3.9.6)
//! plus GDAL `/vsicurl/`, `/vsis3/`, `/vsigs/`, `/vsiaz/` origin-preserving resolution
//! and `EndpointPolicy` remote-origin invariants.
//!
//! Replay:
//! ```text
//! cargo test --test uri_resolution_oracle
//! ```

#![cfg(feature = "kerchunk")]

use zarr_virtual::{
    ChunkLocation, ChunkResolver, EndpointPolicy, KerchunkStore, MemoryStore, Origin,
    resolve_target_uri,
};

/// Pinned RFC 3986 §5.2 vectors verified against Python 3.9.6 `urllib.parse.urljoin`.
/// Note: `resolve_target_uri` preserves the base scheme's original case (e.g., `HTTPS`),
/// so comparisons normalize only the scheme prefix when the base has uppercase scheme letters.
#[test]
fn resolve_target_uri_matches_rfc3986_with_query_and_fragment_schemes() {
    let bases = [
        (
            "https://cdn.example/refs/manifest.json",
            "https://cdn.example",
        ),
        (
            "https://cdn.example/refs/manifest.json?sig=abc",
            "https://cdn.example",
        ),
        ("http://host:8080/refs/manifest.json", "http://host:8080"),
        ("s3://bucket/refs/manifest.json", "s3://bucket"),
        ("gs://bucket/refs/manifest.json", "gs://bucket"),
        ("az://container/refs/manifest.json", "az://container"),
        ("file:///data/refs/manifest.json", "file:///data"),
    ];

    // (relative_href, suffix_after_origin_for_no_base_query, suffix_after_origin_for_base_query)
    let cases: [(&str, &str, &str); 12] = [
        ("data.nc", "/refs/data.nc", "/refs/data.nc"),
        ("./data.nc", "/refs/data.nc", "/refs/data.nc"),
        ("../data/a.nc", "/data/a.nc", "/data/a.nc"),
        ("../../data/a.nc", "/data/a.nc", "/data/a.nc"),
        ("../../../../etc/passwd", "/etc/passwd", "/etc/passwd"),
        (
            "data/a.nc?origin=https://other.example/x",
            "/refs/data/a.nc?origin=https://other.example/x",
            "/refs/data/a.nc?origin=https://other.example/x",
        ),
        (
            "../a.nc?src=s3://bucket/key&v=1",
            "/a.nc?src=s3://bucket/key&v=1",
            "/a.nc?src=s3://bucket/key&v=1",
        ),
        (
            "a.nc#http://frag.example/y",
            "/refs/a.nc#http://frag.example/y",
            "/refs/a.nc#http://frag.example/y",
        ),
        (
            "?token=https://auth.example/cb",
            "/refs/manifest.json?token=https://auth.example/cb",
            "/refs/manifest.json?token=https://auth.example/cb",
        ),
        (
            "#http://section",
            "/refs/manifest.json#http://section",
            "/refs/manifest.json?sig=abc#http://section",
        ),
        (
            "sub/dir/../file.bin?url=file:///tmp/x",
            "/refs/sub/file.bin?url=file:///tmp/x",
            "/refs/sub/file.bin?url=file:///tmp/x",
        ),
        (
            "a/b/./c/../../d.nc?next=https://a/b",
            "/refs/a/d.nc?next=https://a/b",
            "/refs/a/d.nc?next=https://a/b",
        ),
    ];

    let mut failures = Vec::new();
    let mut total = 0usize;

    for (base, origin) in bases {
        let has_base_query = base.contains('?');
        let is_file = base.starts_with("file:///");
        for &(href, suf_no_q, suf_q) in &cases {
            total += 1;
            let suffix = if has_base_query { suf_q } else { suf_no_q };
            let expected = if is_file {
                // For `file:///data/refs/manifest.json`, `origin` is `file:///data` while
                // `../../` climbs to `file:///` (root of filesystem).
                match href {
                    "../../data/a.nc" => "file:///data/a.nc".to_string(),
                    "../../../../etc/passwd" => "file:///etc/passwd".to_string(),
                    _ => format!("{origin}{suffix}"),
                }
            } else {
                format!("{origin}{suffix}")
            };
            match resolve_target_uri(base, href) {
                Ok(got) if got == expected => {}
                Ok(got) => failures.push(format!(
                    "base={base:?} href={href:?}: got={got:?}, expected={expected:?}"
                )),
                Err(e) => failures.push(format!(
                    "base={base:?} href={href:?}: unexpected error {e}, expected={expected:?}"
                )),
            }
        }
    }

    // Explicit scheme and absolute-path targets must still pass through unchanged so
    // EndpointPolicy can enforce origin / SSRF rules.
    let passthrough = [
        (
            "https://cdn.example/refs/m.json",
            "s3://other/k",
            "s3://other/k",
        ),
        (
            "https://cdn.example/refs/m.json",
            "HTTPS://other/k",
            "HTTPS://other/k",
        ),
        (
            "https://cdn.example/refs/m.json",
            "file:///etc/passwd",
            "file:///etc/passwd",
        ),
        (
            "https://cdn.example/refs/m.json",
            "/etc/passwd",
            "/etc/passwd",
        ),
        (
            "https://cdn.example/refs/m.json",
            "/vsicurl/https://other/k",
            "/vsicurl/https://other/k",
        ),
        (
            "https://cdn.example/refs/m.json",
            "/vsis3/b/k",
            "/vsis3/b/k",
        ),
    ];
    for (base, href, expected) in passthrough {
        total += 1;
        let got = resolve_target_uri(base, href).unwrap();
        if got != expected {
            failures.push(format!(
                "passthrough base={base:?} href={href:?}: got={got:?}, expected={expected:?}"
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "RFC 3986 URI oracle failed {}/{total} checks; first 10:\n{}",
        failures.len(),
        failures
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn resolve_target_uri_preserves_gdal_vsi_remote_origins() {
    let vsi_cases = [
        (
            "/vsicurl/https://cdn.example/refs/manifest.json",
            "../data/a.nc",
            "/vsicurl/https://cdn.example/data/a.nc",
        ),
        (
            "/vsicurl/https://cdn.example/refs/manifest.json?sig=abc",
            "./chunk.bin",
            "/vsicurl/https://cdn.example/refs/chunk.bin",
        ),
        (
            "/vsicurl/https://cdn.example/refs/manifest.json",
            "../../../../etc/passwd",
            "/vsicurl/https://cdn.example/etc/passwd",
        ),
        (
            "/vsicurl/http://host:8080/a/b/m.json",
            "../c.nc?origin=https://other.example",
            "/vsicurl/http://host:8080/a/c.nc?origin=https://other.example",
        ),
        (
            "/vsis3/my-bucket/refs/manifest.json",
            "../data/a.nc",
            "/vsis3/my-bucket/data/a.nc",
        ),
        (
            "/vsis3/my-bucket/refs/manifest.json",
            "../../../../etc/passwd",
            "/vsis3/my-bucket/etc/passwd",
        ),
        (
            "/vsigs/my-bucket/a/b/m.json",
            "../c/d.nc?url=https://x",
            "/vsigs/my-bucket/a/c/d.nc?url=https://x",
        ),
        (
            "/vsiaz/my-container/refs/m.json",
            "chunk.bin",
            "/vsiaz/my-container/refs/chunk.bin",
        ),
    ];

    let mut failures = Vec::new();
    let total = vsi_cases.len();
    for (base, href, expected) in vsi_cases {
        match resolve_target_uri(base, href) {
            Ok(got) if got == expected => {}
            Ok(got) => failures.push(format!(
                "vsi base={base:?} href={href:?}: got={got:?}, expected={expected:?}"
            )),
            Err(e) => failures.push(format!(
                "vsi base={base:?} href={href:?}: unexpected error {e}, expected={expected:?}"
            )),
        }
    }

    assert!(
        failures.is_empty(),
        "GDAL /vsi* URI oracle failed {}/{total} checks:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn kerchunk_store_resolves_and_authorizes_vsi_and_query_scheme_targets() {
    let manifest = br#"{
        "version": 1,
        "refs": {
            "a/0": ["../data/chunk.bin?origin=https://other.example", 0, 4]
        }
    }"#;

    let vsi_store = KerchunkStore::builder(MemoryStore::new())
        .manifest_uri("/vsicurl/https://cdn.example/refs/manifest.json")
        .endpoints(EndpointPolicy::default())
        .parse(manifest)
        .unwrap();

    let loc = pollster_block_on(vsi_store.resolve("a/0"))
        .unwrap()
        .unwrap();
    let ChunkLocation::External { uri, .. } = loc else {
        panic!("expected external chunk location");
    };
    assert_eq!(
        uri.as_ref(),
        "/vsicurl/https://cdn.example/data/chunk.bin?origin=https://other.example"
    );
    // Must remain a remote URI authorized under default remote policy (not misclassified as local).
    EndpointPolicy::default()
        .authorize(Origin::Remote, uri.as_ref())
        .expect("resolved /vsicurl/ target must remain a valid remote URI");
}

fn pollster_block_on<F: std::future::Future>(f: F) -> F::Output {
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};
    let mut f = pin!(f);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match f.as_mut().poll(&mut cx) {
        Poll::Ready(v) => v,
        Poll::Pending => panic!("future unexpectedly pending"),
    }
}

/// Pinned POSIX `posixpath.normpath(posixpath.join(dirname(manifest), target))` reference
/// vectors (Python 3.9.6) for relative local filesystem manifest paths containing `.` and `..`.
#[test]
fn resolve_target_uri_normalizes_dot_segments_in_relative_filesystem_bases() {
    let cases: &[(&str, &str, &str)] = &[
        ("./manifest.json", "data.nc", "data.nc"),
        ("./manifest.json", "./data.nc", "data.nc"),
        ("./manifest.json", "../data/a.nc", "../data/a.nc"),
        ("./manifest.json", "../../data/a.nc", "../../data/a.nc"),
        (
            "./manifest.json",
            "../../../data/a.nc",
            "../../../data/a.nc",
        ),
        ("./manifest.json", "../../../../d.nc", "../../../../d.nc"),
        ("./manifest.json", "sub/../d.nc", "d.nc"),
        ("./manifest.json", "../d.nc?v=1", "../d.nc?v=1"),
        ("./manifest.json", "./sub/d.nc#frag", "sub/d.nc#frag"),
        ("./refs/manifest.json", "data.nc", "refs/data.nc"),
        ("./refs/manifest.json", "./data.nc", "refs/data.nc"),
        ("./refs/manifest.json", "../data/a.nc", "data/a.nc"),
        ("./refs/manifest.json", "../../data/a.nc", "../data/a.nc"),
        (
            "./refs/manifest.json",
            "../../../data/a.nc",
            "../../data/a.nc",
        ),
        ("./refs/manifest.json", "../../../../d.nc", "../../../d.nc"),
        ("./refs/manifest.json", "sub/../d.nc", "refs/d.nc"),
        ("./refs/manifest.json", "../d.nc?v=1", "d.nc?v=1"),
        (
            "./refs/manifest.json",
            "./sub/d.nc#frag",
            "refs/sub/d.nc#frag",
        ),
        ("a/./b/manifest.json", "data.nc", "a/b/data.nc"),
        ("a/./b/manifest.json", "./data.nc", "a/b/data.nc"),
        ("a/./b/manifest.json", "../data/a.nc", "a/data/a.nc"),
        ("a/./b/manifest.json", "../../data/a.nc", "data/a.nc"),
        ("a/./b/manifest.json", "../../../data/a.nc", "../data/a.nc"),
        ("a/./b/manifest.json", "../../../../d.nc", "../../d.nc"),
        ("a/./b/manifest.json", "sub/../d.nc", "a/b/d.nc"),
        ("a/./b/manifest.json", "../d.nc?v=1", "a/d.nc?v=1"),
        (
            "a/./b/manifest.json",
            "./sub/d.nc#frag",
            "a/b/sub/d.nc#frag",
        ),
        ("a/b/../c/manifest.json", "data.nc", "a/c/data.nc"),
        ("a/b/../c/manifest.json", "./data.nc", "a/c/data.nc"),
        ("a/b/../c/manifest.json", "../data/a.nc", "a/data/a.nc"),
        ("a/b/../c/manifest.json", "../../data/a.nc", "data/a.nc"),
        (
            "a/b/../c/manifest.json",
            "../../../data/a.nc",
            "../data/a.nc",
        ),
        ("a/b/../c/manifest.json", "../../../../d.nc", "../../d.nc"),
        ("a/b/../c/manifest.json", "sub/../d.nc", "a/c/d.nc"),
        ("a/b/../c/manifest.json", "../d.nc?v=1", "a/d.nc?v=1"),
        (
            "a/b/../c/manifest.json",
            "./sub/d.nc#frag",
            "a/c/sub/d.nc#frag",
        ),
        ("./a/b/c/manifest.json", "data.nc", "a/b/c/data.nc"),
        ("./a/b/c/manifest.json", "./data.nc", "a/b/c/data.nc"),
        ("./a/b/c/manifest.json", "../data/a.nc", "a/b/data/a.nc"),
        ("./a/b/c/manifest.json", "../../data/a.nc", "a/data/a.nc"),
        ("./a/b/c/manifest.json", "../../../data/a.nc", "data/a.nc"),
        ("./a/b/c/manifest.json", "../../../../d.nc", "../d.nc"),
        ("./a/b/c/manifest.json", "sub/../d.nc", "a/b/c/d.nc"),
        ("./a/b/c/manifest.json", "../d.nc?v=1", "a/b/d.nc?v=1"),
        (
            "./a/b/c/manifest.json",
            "./sub/d.nc#frag",
            "a/b/c/sub/d.nc#frag",
        ),
        ("../refs/manifest.json", "data.nc", "../refs/data.nc"),
        ("../refs/manifest.json", "./data.nc", "../refs/data.nc"),
        ("../refs/manifest.json", "../data/a.nc", "../data/a.nc"),
        (
            "../refs/manifest.json",
            "../../data/a.nc",
            "../../data/a.nc",
        ),
        (
            "../refs/manifest.json",
            "../../../data/a.nc",
            "../../../data/a.nc",
        ),
        (
            "../refs/manifest.json",
            "../../../../d.nc",
            "../../../../d.nc",
        ),
        ("../refs/manifest.json", "sub/../d.nc", "../refs/d.nc"),
        ("../refs/manifest.json", "../d.nc?v=1", "../d.nc?v=1"),
        (
            "../refs/manifest.json",
            "./sub/d.nc#frag",
            "../refs/sub/d.nc#frag",
        ),
        ("a/b/../manifest.json", "data.nc", "a/data.nc"),
        ("a/b/../manifest.json", "./data.nc", "a/data.nc"),
        ("a/b/../manifest.json", "../data/a.nc", "data/a.nc"),
        ("a/b/../manifest.json", "../../data/a.nc", "../data/a.nc"),
        (
            "a/b/../manifest.json",
            "../../../data/a.nc",
            "../../data/a.nc",
        ),
        ("a/b/../manifest.json", "../../../../d.nc", "../../../d.nc"),
        ("a/b/../manifest.json", "sub/../d.nc", "a/d.nc"),
        ("a/b/../manifest.json", "../d.nc?v=1", "d.nc?v=1"),
        ("a/b/../manifest.json", "./sub/d.nc#frag", "a/sub/d.nc#frag"),
        ("refs//sub/./manifest.json", "data.nc", "refs/sub/data.nc"),
        ("refs//sub/./manifest.json", "./data.nc", "refs/sub/data.nc"),
        (
            "refs//sub/./manifest.json",
            "../data/a.nc",
            "refs/data/a.nc",
        ),
        ("refs//sub/./manifest.json", "../../data/a.nc", "data/a.nc"),
        (
            "refs//sub/./manifest.json",
            "../../../data/a.nc",
            "../data/a.nc",
        ),
        (
            "refs//sub/./manifest.json",
            "../../../../d.nc",
            "../../d.nc",
        ),
        ("refs//sub/./manifest.json", "sub/../d.nc", "refs/sub/d.nc"),
        ("refs//sub/./manifest.json", "../d.nc?v=1", "refs/d.nc?v=1"),
        (
            "refs//sub/./manifest.json",
            "./sub/d.nc#frag",
            "refs/sub/sub/d.nc#frag",
        ),
    ];

    let mut failures = Vec::new();
    for &(base, href, expected) in cases {
        match resolve_target_uri(base, href) {
            Ok(got) if got == expected => {}
            Ok(got) => failures.push(format!(
                "base={base:?} href={href:?}: got={got:?}, expected={expected:?}"
            )),
            Err(e) => failures.push(format!(
                "base={base:?} href={href:?}: unexpected error {e}, expected={expected:?}"
            )),
        }
    }

    assert!(
        failures.is_empty(),
        "{} of {} relative-filesystem POSIX vectors failed:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n"),
    );

    // End-to-end: a manifest at `a/b/../c/manifest.json` referencing `../d.nc` resolves
    // cleanly to `a/d.nc` (no leftover `..`) and passes `LocalTargets::AnyPath`.
    let manifest = br#"{"version":1,"refs":{"x/0":["../d.nc",0,4]}}"#;
    let local_policy = EndpointPolicy::default().local_targets(zarr_virtual::LocalTargets::AnyPath);
    let store = KerchunkStore::builder(MemoryStore::new())
        .manifest_uri("a/b/../c/manifest.json")
        .endpoints(local_policy.clone())
        .parse(manifest)
        .unwrap();
    let loc = pollster_block_on(store.resolve("x/0")).unwrap().unwrap();
    let ChunkLocation::External { uri, .. } = loc else {
        panic!("expected external location");
    };
    assert_eq!(uri.as_ref(), "a/d.nc");
    local_policy
        .authorize(Origin::Local, &uri)
        .expect("normalized relative sibling path must not be rejected as traversal");
}

/// Regression oracle for #57 (part 1): RFC 3986 network-path targets (`//host/path`)
/// against HTTP/HTTPS bases must inherit the base scheme instead of short-circuiting on `/`.
#[test]
#[ignore = "tracks #57: resolve_target_uri bypasses RFC 3986 //host/path resolution"]
fn resolve_target_uri_protocol_relative_http_57() {
    let resolved =
        resolve_target_uri("https://cdn.example/refs/m.json", "//cdn.example/data/a.nc").unwrap();
    assert_eq!(resolved, "https://cdn.example/data/a.nc");
}

/// Regression oracle for #57 (part 2): query-only and fragment-only targets against
/// relative filesystem manifest paths must preserve the manifest filename.
#[test]
#[ignore = "tracks #57: resolve_target_uri drops relative manifest filename on ?query/#fragment"]
fn resolve_target_uri_relative_query_and_fragment_57() {
    assert_eq!(
        resolve_target_uri("refs/m.json", "?rev=2").unwrap(),
        "refs/m.json?rev=2"
    );
    assert_eq!(
        resolve_target_uri("refs/m.json", "#part").unwrap(),
        "refs/m.json#part"
    );
    assert_eq!(
        resolve_target_uri("m.json", "?rev=2").unwrap(),
        "m.json?rev=2"
    );
}

/// Regression oracle for #56: Kerchunk v1 manifests with non-empty `gen` must return
/// `ErrorKind::Unsupported` instead of silently parsing and turning generated chunks into holes.
#[test]
#[ignore = "tracks #56: Kerchunk v1 gen references silently become missing chunks"]
fn kerchunk_nonempty_gen_returns_unsupported_56() {
    let manifest = br#"{
        "version": 1,
        "refs": { ".zgroup": "{\"zarr_format\": 2}" },
        "gen": [{
            "key": "a/{{i}}",
            "url": "https://example.org/data.bin",
            "offset": "{{i}}",
            "length": "1",
            "dimensions": { "i": { "stop": 2 } }
        }]
    }"#;
    let err = KerchunkStore::builder(MemoryStore::new())
        .parse(manifest)
        .expect_err("non-empty gen must be rejected as Unsupported, not silently ignored");
    assert_eq!(err.kind(), zarr_virtual::ErrorKind::Unsupported);
}
