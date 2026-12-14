"""Generate Icechunk repositories with the official Python `icechunk` and record what it reads.

usage: gen_icechunk.py OUT_DIR LABEL [SPEC_VERSION]
Writes OUT_DIR/icechunk/<LABEL>/{repo/,objects/,expected.json}. The expectations come from
reading every key back through icechunk's own zarr store, per snapshot (branch tip, tag, id).
"""
import json, os, sys
import numpy as np
import zarr
import icechunk as ic
from zarr.core.buffer import default_buffer_prototype
from zarr.abc.store import RangeByteRequest, SuffixByteRequest

out_dir, label = sys.argv[1], sys.argv[2]
spec = int(sys.argv[3]) if len(sys.argv) > 3 else None
root = os.path.abspath(os.path.join(out_dir, "icechunk", label))
repo_dir, obj_dir = os.path.join(root, "repo"), os.path.join(root, "objects")
os.makedirs(obj_dir, exist_ok=True)
BLOB = bytes((i * 13 + 5) % 256 for i in range(1024))
with open(os.path.join(obj_dir, "blob.bin"), "wb") as f: f.write(BLOB)
# zarr-virtual#84: Icechunk URL-encodes `file://` locations (`sp ace.bin` -> `sp%20ace.bin`)
# and percent-decodes them once on read (`pct%25.bin` -> `pct%.bin`; `p%q.bin` stays literal).
ENC_FILES = {"sp ace.bin": "sp ace.bin", "pct%25.bin": "pct%.bin", "p%q.bin": "p%q.bin"}
for i, name in enumerate(ENC_FILES.values()):
    with open(os.path.join(obj_dir, name), "wb") as f: f.write(bytes([i + 1] * 8))
# zarr-virtual#83: from 1000 virtual refs in a manifest, icechunk 2.x spec v2 stores each
# location Zstd-compressed against a per-manifest dictionary (`ChunkRef.compressed_location`).
MANY = 1200
MANY_FILES = [f"many/part-{j:05d}/blob {j}.bin" for j in range(37)]  # the space gets URL-encoded
for j, name in enumerate(MANY_FILES):
    os.makedirs(os.path.dirname(os.path.join(obj_dir, name)), exist_ok=True)
    with open(os.path.join(obj_dir, name), "wb") as f: f.write(bytes((i * 7 + j) % 256 for i in range(1024)))
HUGE = 123456789012345678901234567890  # not representable as f64: must round-trip textually
BEYOND_F64 = 10**400  # exceeds f64::MAX: serde_json::Value cannot hold it at all
RAW_VALUE_KEY = {"$serde_json::private::RawValue": "123"}  # serde_json's raw_value marker key
prefix = "file://" + obj_dir + "/"

cfg = ic.RepositoryConfig.default()
cfg.inline_chunk_threshold_bytes = 16
cfg.set_virtual_chunk_container(ic.VirtualChunkContainer(prefix, ic.local_filesystem_store(obj_dir)))
kw = {}
if spec is not None: kw["spec_version"] = spec
storage = ic.local_filesystem_storage(repo_dir)
repo = ic.Repository.create(storage, config=cfg, **kw)

# --- commit 1: group + array with inline (tiny), native (large) and virtual chunks
s = repo.writable_session("main")
g = zarr.open_group(s.store, mode="w", zarr_format=3)
g.attrs["title"] = "oracle"
g.attrs["huge"] = HUGE
g.attrs["beyond_f64"] = BEYOND_F64
g.attrs["raw_value_key"] = RAW_VALUE_KEY
a = g.create_array("temp", shape=(4, 8), chunks=(2, 4), dtype="u1", fill_value=7, compressors=None)
a[0:2, 0:4] = np.arange(8, dtype="u1").reshape(2, 4) + 1      # 8 bytes   -> inline
sub = g.create_group("sub")
b = sub.create_array("big", shape=(64,), chunks=(32,), dtype="u1", fill_value=0, compressors=None)
b[0:32] = np.arange(32, dtype="u1") + 100                      # 32 bytes  -> native chunk
b[32:64] = np.arange(32, dtype="u1") + 200
v = g.create_array("virt", shape=(4,), chunks=(2,), dtype="u1", fill_value=0, compressors=None)
s.store.set_virtual_ref("virt/c/0", prefix + "blob.bin", offset=10, length=2)
s.store.set_virtual_ref("virt/c/1", prefix + "blob.bin", offset=1000, length=2)
v.attrs["huge"] = HUGE
v.attrs["neg"] = -HUGE
v.attrs["beyond_f64"] = -BEYOND_F64
v.attrs["raw_value_key"] = RAW_VALUE_KEY
enc = g.create_array("enc", shape=(6,), chunks=(2,), dtype="u1", fill_value=0, compressors=None)
for i, written in enumerate(ENC_FILES):
    s.store.set_virtual_ref(f"enc/c/{i}", prefix + written, offset=1, length=2)
many = g.create_array("many", shape=(MANY,), chunks=(1,), dtype="u1", fill_value=0, compressors=None)
for i in range(MANY):
    s.store.set_virtual_ref(f"many/c/{i}", prefix + MANY_FILES[i % len(MANY_FILES)].replace(" ", "%20"),
                            offset=(i * 5) % 1000, length=1)
c1 = s.commit("first")
repo.create_tag("v1", c1)

# --- commit 2: overwrite a chunk, add a chunk
s = repo.writable_session("main")
g = zarr.open_group(s.store, mode="r+")
g["temp"][2:4, 4:8] = np.full((2, 4), 99, dtype="u1")
g["sub/big"][0:32] = np.arange(32, dtype="u1") + 50
c2 = s.commit("second")
repo.create_branch("dev", c1)
# zarr-virtual#84: ref names Icechunk accepts. Spec v1 refuses `/` (refs are `refs/<kind>.<name>/`
# objects); spec v2 keeps refs inside the `repo` object and accepts any name. (`p%q` is valid in
# both, but object_store percent-encodes it on a local spec-v1 filesystem, which the oracle's
# literal-path FsStore does not emulate.)
# The oracle must keep exercising compressed locations: with spec v2 the manifest holding
# `many` carries a trained Zstd dictionary; with spec v1 no manifest ever does.
import glob, zstandard
ZSTD_DICT_MAGIC = bytes([0x37, 0xA4, 0x30, 0xEC])
with_dict = 0
for path in glob.glob(os.path.join(repo_dir, "manifests", "*")):
    with open(path, "rb") as f: raw = f.read()
    body = zstandard.ZstdDecompressor().decompressobj().decompress(raw[39:]) if raw[38] == 1 else raw[39:]
    with_dict += ZSTD_DICT_MAGIC in body
assert (with_dict > 0) == (spec == 2), f"spec {spec}: {with_dict} manifests with a location dictionary"
EXTRA_REFS = [("branch", "a..b", c1), ("tag", "a b", c2)]
if spec == 2:
    EXTRA_REFS += [("branch", "feature/x", c2), ("tag", "rel/1.0", c1), ("tag", "p%q", c2)]
for kind, name, snap in EXTRA_REFS:
    (repo.create_branch if kind == "branch" else repo.create_tag)(name, snap)

def dump(session):
    st = session.store
    z = zarr.open_group(st, mode="r")
    nodes = {}
    for path, node in z.members(max_depth=None):
        if isinstance(node, zarr.Array):
            nodes[path] = {"kind": "array", "shape": list(node.shape), "chunks": list(node.chunks),
                           "dtype": str(node.dtype), "fill_value": int(node.fill_value)}
        else:
            nodes[path] = {"kind": "group"}
    keys = []
    import asyncio
    async def go():
        ks = [k async for k in st.list()]
        res = []
        proto = default_buffer_prototype()
        for k in sorted(ks):
            if k.endswith("zarr.json"): pass
            full = await st.get(k, proto)
            fb = None if full is None else full.to_bytes()
            entry = {"key": k, "bytes": None if fb is None else fb.hex(), "ranges": []}
            # zarr.json is re-serialized per implementation: only whole-document JSON is comparable.
            if fb is not None and not k.endswith("zarr.json"):
                n = len(fb)
                for (s_, e_) in [(0, 1), (1, min(3, n)), (0, n)]:
                    if s_ >= e_ or e_ > n: continue
                    r = await st.get(k, proto, byte_range=RangeByteRequest(s_, e_))
                    entry["ranges"].append({"start": s_, "end": e_, "bytes": r.to_bytes().hex()})
                for sfx in (1, 3, n):
                    if sfx > n: continue
                    r = await st.get(k, proto, byte_range=SuffixByteRequest(sfx))
                    entry["ranges"].append({"suffix": sfx, "bytes": r.to_bytes().hex()})
            res.append(entry)
        # keys that must be absent: hole chunks inside the grid
        for k in ["temp/c/1/0", "temp/c/0/1", "sub/big/c/2", "virt/c/5", "nothing/zarr.json", f"many/c/{MANY}"]:
            if k not in ks:
                assert await st.get(k, proto) is None, k
                res.append({"key": k, "bytes": None, "ranges": []})
        return res
    return {"nodes": nodes, "keys": asyncio.run(go())}

# Reopen with the container authorized so the official reader can serve virtual chunks.
try:
    from icechunk.credentials import LocalFileSystemAccess as _la
except ImportError:  # icechunk 1.x has no sentinel; `None` is its documented spelling
    _la = None
repo = ic.Repository.open(storage, authorize_virtual_chunk_access={prefix: _la})

expected = {"icechunk": ic.__version__, "zarr": zarr.__version__, "versions": {}}
expected["versions"]["branch:main"] = {"snapshot": c2, **dump(repo.readonly_session(branch="main"))}
expected["versions"]["tag:v1"] = {"snapshot": c1, **dump(repo.readonly_session(tag="v1"))}
expected["versions"]["branch:dev"] = {"snapshot": c1, **dump(repo.readonly_session(branch="dev"))}
for kind, name, snap in EXTRA_REFS:
    sess = repo.readonly_session(**{kind: name})
    expected["versions"][f"{kind}:{name}"] = {"snapshot": snap, **dump(sess)}
expected["versions"]["snapshot:" + c1] = {"snapshot": c1, **dump(repo.readonly_session(snapshot_id=c1))}
expected["objects_prefix"] = prefix
with open(os.path.join(root, "expected.json"), "w") as f: json.dump(expected, f, indent=1)
print("icechunk", ic.__version__, "spec", spec, "keys", len(expected["versions"]["branch:main"]["keys"]))
