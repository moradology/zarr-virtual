# zarr-virtual fuzz harness

`cargo-fuzz` targets (nightly). Both use in-memory stores only: no network or filesystem access.

| Target | Input | Invariants |
|---|---|---|
| `kerchunk_policy` | manifest (structured or raw JSON), origin, config, operations | every backend read is authorized by the store's endpoint policy; `Forbidden` operations perform zero backend reads; inline and external reads respect `max_chunk_bytes`; single `get`, batched `fetch_chunk_payloads`, `get_range` and `get_ranges_for_key` agree |
| `icechunk_snapshot` | arrays / manifests / chunk refs, envelopes (v1/v2, zstd or raw), ref kind, budgets (incl. `usize::MAX`), object corruption | no panics or overflow; reads respect `max_chunk_bytes`; for uncorrupted repos every chunk equals a declared ref's bytes (inline payload or slice of the backing object); single and batched reads agree; external reads are authorized |

```sh
cargo install cargo-fuzz
cd fuzz
# Seeds live in seeds/<target>; new inputs go to corpus/<target> (git-ignored).
cargo +nightly fuzz run kerchunk_policy corpus/kerchunk_policy seeds/kerchunk_policy -- -max_total_time=60
cargo +nightly fuzz run icechunk_snapshot corpus/icechunk_snapshot seeds/icechunk_snapshot -- -max_total_time=60
```

The crate is `#![forbid(unsafe_code)]`, so `-s none` (no sanitizer) is a reasonable speed-up.
On hosts whose default Cargo target is not `*-gnu` (e.g. musl), pass `--target x86_64-unknown-linux-gnu`.

The harness enables the private `__fixtures` feature of `zarr-virtual` to reuse its Icechunk
FlatBuffer builders; that feature is not part of the public API.
