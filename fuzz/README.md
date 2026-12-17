# zarr-virtual fuzz harness

`cargo-fuzz` targets (nightly). All use in-memory stores only: no network or filesystem access.

| Target | Input | Invariants |
|---|---|---|
| `kerchunk_policy` | manifest (structured or raw JSON), origin, `EndpointPolicy` (`RemoteTargets::{PublicOnly, Unrestricted, Prefixes}`, `LocalTargets::{Forbidden, AnyPath, Under}`), `ReadLimits`, operations | every backend read is a `get_external` of a URI the store's `EndpointPolicy` authorizes for its `origin()`; `Forbidden` operations perform zero backend reads (a `get_many` batch containing any forbidden key fails before its first read); inline and external reads respect `max_chunk_bytes` and `GetOptions::max_bytes`; single `get`, batched `get_many`, `GetRange::Bounded` / `Suffix` reads and `get_ranges` agree |
| `icechunk_snapshot` | arrays / manifests / chunk refs, envelopes (v1/v2, zstd or raw), `IcechunkRef` (snapshot, branch/tag `ref.json`, `main` via the v2 `repo` object, unknown snapshot id), `config.yaml` source and `UndeclaredContainers`, `EndpointPolicy`, `ReadLimits` (incl. `usize::MAX`), object corruption | no panics or overflow; reads respect `max_chunk_bytes`; for uncorrupted repos every chunk equals a servable declared ref's bytes (inline payload or slice of the backing object); single and batched (`get_many`) reads agree; external reads pass the endpoint policy and the declared virtual chunk containers, and `Forbidden` reads perform zero external reads |
| `hierarchy_equivalence` | bounded group and array tree | walked and consolidated v2 and v3 hierarchies match the generated nodes, attributes, array metadata and encoding-specific chunk keys |

```sh
cargo install cargo-fuzz
cd fuzz
# Seeds live in seeds/<target>; new inputs go to corpus/<target> (git-ignored).
cargo +nightly fuzz run kerchunk_policy corpus/kerchunk_policy seeds/kerchunk_policy -- -max_total_time=60
cargo +nightly fuzz run icechunk_snapshot corpus/icechunk_snapshot seeds/icechunk_snapshot -- -max_total_time=60
cargo +nightly fuzz run hierarchy_equivalence corpus/hierarchy_equivalence seeds/hierarchy_equivalence -- -max_total_time=60
```

The crate is `#![forbid(unsafe_code)]`, so `-s none` (no sanitizer) is a reasonable speed-up.
On hosts whose default Cargo target is not `*-gnu` (e.g. musl), pass `--target x86_64-unknown-linux-gnu`.

The Kerchunk and Icechunk seeds predate the 0.1 API port; they still decode (the input layouts were kept byte-compatible where
cheap) but map onto the new operations and policy knobs only approximately.

The harness enables the private `__fixtures` feature of `zarr-virtual` to reuse its Icechunk
FlatBuffer builders; that feature is not part of the public API.
