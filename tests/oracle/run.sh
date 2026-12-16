#!/usr/bin/env bash
# Differential oracle: generate fixtures with the pinned reference implementations, then run
# the ignored `oracle` integration test against them. Needs `uv` and network access.
#
#   tests/oracle/run.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
out="${1:-$(mktemp -d)}"
if [[ -e "$out/kerchunk" || -e "$out/icechunk" ]]; then
  echo "error: refusing to overwrite existing $out/kerchunk or $out/icechunk" >&2
  exit 1
fi
mkdir -p -- "$out"
out="$(CDPATH= cd -- "$out" && pwd -P)"

# Reference pins. Bump deliberately; the oracle is only meaningful against known versions.
FSSPEC=2026.9.0
ZARR=3.4.2
NUMPY_PIN="numpy==2.5.5"
# Only used by the generator to look inside manifests (Python 3.12 has no stdlib zstd).
ZSTANDARD_PIN="zstandard==0.25.0"
# icechunk 1.1.x writes on-disk spec v1; 2.x can write v1 and v2.
ICECHUNK_V1=1.1.21
ICECHUNK_V2=2.4.1

uv run --no-project --python 3.12 --with "fsspec==$FSSPEC" --with "zarr==$ZARR" --with "$NUMPY_PIN" \
  python -I "$here/gen_kerchunk.py" "$out"

uv run --no-project --python 3.12 --with "icechunk==$ICECHUNK_V1" --with "zarr==$ZARR" --with "$NUMPY_PIN" \
  --with "$ZSTANDARD_PIN" \
  python "$here/gen_icechunk.py" "$out" "icechunk-$ICECHUNK_V1-spec1"
for spec in 1 2; do
  uv run --no-project --python 3.12 --with "icechunk==$ICECHUNK_V2" --with "zarr==$ZARR" --with "$NUMPY_PIN" \
    --with "$ZSTANDARD_PIN" \
    python "$here/gen_icechunk.py" "$out" "icechunk-$ICECHUNK_V2-spec$spec" "$spec"
done

cd "$repo"
ZARR_VIRTUAL_ORACLE_DIR="$out" cargo test --features icechunk-dictionaries --test oracle -- --ignored --nocapture
