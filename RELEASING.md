# Releasing

## Release verification

Before tagging a release, on the commit to be tagged:

```sh
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-features
cargo test --doc --all-features
tests/oracle/run.sh   # differential oracle; needs `uv` and network access
```

The oracle generates fixtures with pinned reference implementations (fsspec's `ReferenceFileSystem` and the Python `icechunk` package, on-disk spec v1 and v2) and checks that `zarr-virtual` returns the same bytes. It runs in CI on every pull request. Tag only after it passes on the tagged commit.

## Steps

1. Bump `version` in `Cargo.toml` and update the release notes.
2. Run the verification above.
3. Tag `vX.Y.Z` on the verified commit and push the tag.
