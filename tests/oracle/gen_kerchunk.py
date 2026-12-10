"""Generate Kerchunk v1 manifests and the expected results from fsspec's ReferenceFileSystem.

usage: gen_kerchunk.py OUT_DIR
Writes OUT_DIR/kerchunk/<case>/{manifest.json,objects/...} and OUT_DIR/kerchunk/expected.json.
"""
import base64, json, os, sys
import fsspec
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
        for (s, e) in ranges:
            try:
                got = fs.cat_file(k, start=s, end=e)
                exp = got.hex()
            except FileNotFoundError:
                exp = None
            cases_out.append({"key": k, "start": s, "end": e, "bytes": exp})
    # zarr-virtual lists only metadata keys and sub-directories (chunk keys are omitted by
    # design, bounding the directory index), and an unknown prefix lists as empty. Project the
    # fsspec listing onto that documented contract.
    META = {".zarray", ".zgroup", ".zattrs", ".zmetadata", "zarr.json"}
    listing = {}
    for p in ["", "a", "g", "g/b", "nope"]:
        try:
            ents = fs.ls(p, detail=True)
        except FileNotFoundError:
            ents = []
        names = {os.path.basename(e["name"].rstrip("/")) for e in ents
                 if e["type"] == "directory" or os.path.basename(e["name"]) in META}
        listing[p] = sorted(names)
    expected[name] = {"cases": cases_out, "listing": listing,
                      "fsspec": fsspec.__version__}
with open(os.path.join(out, "expected.json"), "w") as f: json.dump(expected, f, indent=1)
print("kerchunk fixtures:", len(expected), "fsspec", fsspec.__version__)
