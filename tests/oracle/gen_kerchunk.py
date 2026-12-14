"""Generate Kerchunk v1 manifests and the expected results from fsspec's ReferenceFileSystem.

usage: gen_kerchunk.py OUT_DIR
Writes OUT_DIR/kerchunk/<case>/{manifest.json,objects/...} and OUT_DIR/kerchunk/expected.json.
The `nonfinite_*` cases wrap stores written by `zarr-python`, whose metadata holds the bare
`NaN` / `Infinity` / `-Infinity` tokens of Python's `json` module (zarr-virtual#83).
"""
import base64, json, math, os, sys
import fsspec
import numpy as np
import zarr
from fsspec.implementations.reference import ReferenceFileSystem

out = os.path.join(sys.argv[1], "kerchunk")
os.makedirs(out, exist_ok=True)
DATA = bytes((i * 7 + 3) % 256 for i in range(256))
ZARRAY = json.dumps({"zarr_format": 2, "shape": [4, 4], "chunks": [2, 2], "dtype": "|u1",
                     "compressor": None, "fill_value": 0, "filters": None, "order": "C"})
ZGROUP = json.dumps({"zarr_format": 2})

def b64(b): return "base64:" + base64.b64encode(b).decode()

cases = {}
# case name -> (refs, templates)
cases["mixed"] = ({
    ".zgroup": ZGROUP,
    "a/.zarray": ZARRAY,
    "a/.zattrs": json.dumps({"k": "v"}),
    "a/0.0": ["{{u}}/blob.bin", 0, 4],
    "a/0.1": ["{{u}}/blob.bin", 10, 16],
    "a/1.0": b64(b"\x00\x01\x02\xff"),
    "a/1.1": "plain inline text",
    "a/whole": ["{{u}}/small.bin"],
    "a/empty": ["{{u}}/blob.bin", 5, 0],
    "a/tail": ["{{u}}/blob.bin", 250, 6],
    "g/.zgroup": ZGROUP,
    "g/b/.zarray": ZARRAY,
    "g/b/0.0": b64(b""),
}, {"u": "objects"})
cases["nested_templates"] = ({
    ".zgroup": ZGROUP,
    "x/.zarray": ZARRAY,
    "x/0.0": ["{{d}}/{{f}}", 1, 8],
    "x/0.1": ["{{d}}/{{f}}", 100, 50],
}, {"d": "objects", "f": "blob.bin"})
cases["no_templates"] = ({
    ".zgroup": ZGROUP,
    "x/.zarray": ZARRAY,
    "x/0.0": ["objects/blob.bin", 0, 256],
    "x/1.1": ["objects/small.bin"],
}, {})

# --- zarr-virtual#83: stores written by zarr-python, non-finite floats included -------------
NONFINITE = [float("nan"), float("inf"), float("-inf")]
META_NAMES = (".zgroup", ".zarray", ".zattrs", ".zmetadata", "zarr.json")

def encode_nonfinite(v):
    """Non-finite floats as the strings Zarr uses for them (zarr-virtual's decoded view)."""
    if isinstance(v, float) and not math.isfinite(v):
        return "NaN" if math.isnan(v) else ("Infinity" if v > 0 else "-Infinity")
    if isinstance(v, dict): return {k: encode_nonfinite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [encode_nonfinite(x) for x in v]
    if isinstance(v, np.generic): return encode_nonfinite(v.item())
    return v

def write_zarr(path, zarr_format, consolidated):
    """A small hierarchy as zarr-python writes it, and what zarr-python reads back from it."""
    store = zarr.storage.LocalStore(path)
    g = zarr.open_group(store, mode="w", zarr_format=zarr_format)
    g.attrs["valid_range"] = NONFINITE
    g.attrs["strings"] = ["NaN", "Infinity", "-Infinity", "[NaN, Infinity]"]
    t = g.create_array("t", shape=(4,), chunks=(2,), dtype="f8", fill_value=float("nan"), compressors=None)
    t.attrs["missing_value"] = float("nan")
    t.attrs["nested"] = {"lo": float("-inf"), "hi": float("inf"), "mixed": [1, float("nan"), "NaN", None, 2.5]}
    t[0:2] = [1.0, float("inf")]
    sub = g.create_group("sub")
    sub.attrs["scale"] = float("inf")
    u = sub.create_array("u", shape=(2,), chunks=(2,), dtype="f4", fill_value=float("-inf"), compressors=None)
    u.attrs["plain"] = {"n": 1, "s": "Infinity"}
    if consolidated:
        zarr.consolidate_metadata(store)
    z = zarr.open_group(zarr.storage.LocalStore(path), mode="r")
    nodes = {"": {"kind": "group", "attrs": encode_nonfinite(dict(z.attrs))}}
    for p, node in z.members(max_depth=None):
        n = {"kind": "group", "attrs": encode_nonfinite(dict(node.attrs))}
        if isinstance(node, zarr.Array):
            n.update(kind="array", fill_value=encode_nonfinite(node.fill_value))
        nodes[p] = n
    return nodes

def refs_of(path, as_objects):
    """Kerchunk refs for every file below `path`: metadata as text (or as JSON objects, which
    `json.dump` then writes with bare tokens in the manifest itself), chunks as base64."""
    refs, bare = {}, 0
    for dirpath, _, files in os.walk(path):
        for fn in files:
            full = os.path.join(dirpath, fn)
            key = os.path.relpath(full, path).replace(os.sep, "/")
            with open(full, "rb") as f: data = f.read()
            if fn in META_NAMES:
                text = data.decode()
                bare += sum(text.count(t) for t in ("NaN,", "Infinity,", "-Infinity,", ": NaN", ": Infinity", ": -Infinity"))
                refs[key] = json.loads(text) if as_objects else text
            else:
                refs[key] = b64(data)
    assert bare > 0, f"zarr-python wrote no bare NaN/Infinity tokens under {path}"
    return refs

zarr_nodes, object_keys = {}, {}
for zname, (fmt, cons, as_objects) in {
    "nonfinite_v2": (2, False, False),
    "nonfinite_v2_consolidated": (2, True, False),
    "nonfinite_v2_objects": (2, False, True),
    "nonfinite_v3": (3, False, False),
    "nonfinite_v3_consolidated": (3, True, False),
    "nonfinite_v3_objects": (3, True, True),
}.items():
    src = os.path.join(out, "_zarr_python", zname)
    zarr_nodes[zname] = write_zarr(src, fmt, cons)
    refs = refs_of(src, as_objects)
    cases[zname] = (refs, {})
    object_keys[zname] = sorted(k for k, v in refs.items() if isinstance(v, dict))

expected = {}
for name, (refs, templates) in cases.items():
    d = os.path.join(out, name)
    os.makedirs(os.path.join(d, "objects"), exist_ok=True)
    with open(os.path.join(d, "objects", "blob.bin"), "wb") as f: f.write(DATA)
    with open(os.path.join(d, "objects", "small.bin"), "wb") as f: f.write(b"small-object")
    manifest = {"version": 1, "refs": refs}
    if templates: manifest["templates"] = templates
    with open(os.path.join(d, "manifest.json"), "w") as f: json.dump(manifest, f)

    # The oracle resolves relative targets against `d`; fsspec needs absolute/local paths.
    fs = ReferenceFileSystem(fo=os.path.join(d, "manifest.json"), remote_protocol="file",
                             target_protocol="file", template_overrides=None)
    # Rewrite relative targets to absolute for fsspec only (kerchunk relative-ref semantics
    # are a zarr-virtual extension; fsspec has no notion of a manifest-relative base).
    abs_refs = {}
    tmpl = {k: v.replace("objects", os.path.join(d, "objects")) if k in ("u", "d") else v
            for k, v in templates.items()}
    for k, v in refs.items():
        if isinstance(v, list):
            v = [os.path.join(d, v[0]) if not templates and not v[0].startswith("{{") else v[0]] + v[1:]
        abs_refs[k] = v
    m2 = {"version": 1, "refs": abs_refs}
    if tmpl: m2["templates"] = tmpl
    fs = ReferenceFileSystem(fo=m2, remote_protocol="file")

    keys = sorted(refs) + ["missing", "a/9.9", "g/b/7.7", "nope/.zarray"]
    ranges = [(None, None), (0, 1), (1, 3), (2, 1000), (0, 0), (3, 3), (-3, None), (-1000, None), (4, None)]
    cases_out = []
    for k in keys:
        # fsspec serves an object-valued reference as `json.dumps(obj)`; zarr-virtual serializes
        # it compactly. Only the JSON content of such a key is comparable, not its bytes.
        for (s, e) in (ranges if k not in object_keys.get(name, ()) else ranges[:1]):
            try:
                got = fs.cat_file(k, start=s, end=e)
                exp = got.hex()
            except FileNotFoundError:
                exp = None
            cases_out.append({"key": k, "start": s, "end": e, "bytes": exp})
    # zarr-virtual lists all manifest keys (metadata and chunks) and sub-directories, matching
    # fsspec's ReferenceFileSystem.ls(), and an unknown prefix lists as empty.
    listing = {}
    for p in ["", "a", "g", "g/b", "nope", "t", "sub", "sub/u"]:
        try:
            ents = fs.ls(p, detail=True)
        except FileNotFoundError:
            ents = []
        names = {os.path.basename(e["name"].rstrip("/")) for e in ents}
        listing[p] = sorted(names)
    expected[name] = {"cases": cases_out, "listing": listing,
                      "fsspec": fsspec.__version__}
    if name in zarr_nodes:
        expected[name].update(nodes=zarr_nodes[name], json_keys=object_keys[name], zarr=zarr.__version__)
with open(os.path.join(out, "expected.json"), "w") as f: json.dump(expected, f, indent=1)
print("kerchunk fixtures:", len(expected), "fsspec", fsspec.__version__, "zarr", zarr.__version__)
