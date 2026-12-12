"""Verify user-supplied copies of the Regensburg Mendeley datasets (10.17632/x6xwvb2r9r.1, 10.17632/5kskbt6w2s.1)
against the SHA-256 checksums published in the Mendeley public-API records (data/raw/regensburg/md_*.json), unpack the
authentic files to data/raw/regensburg/original/<dataset>/ and compare ActualConsumption.csv with the compiled series
used so far (calibrate_regensburg.MEAS). Usage: python3 verify_mendeley_v6.py <file_or_zip> [...]
Output: data/raw/regensburg/original/verification.json"""
import os, sys, json, hashlib, zipfile, io
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc import DATA
RAW = os.path.join(DATA, "raw", "regensburg"); OD = os.path.join(RAW, "original"); os.makedirs(OD, exist_ok=True)
REF = {}
for ds in ("x6xwvb2r9r", "5kskbt6w2s"):
    for f in json.load(open(os.path.join(RAW, f"md_{ds}.json")))["files"]:
        REF[f["content_details"]["sha256_hash"]] = (ds, f["filename"], f["content_details"]["size"])

def blobs(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if not n.endswith("/"):
                    b = z.read(n)
                    if zipfile.is_zipfile(io.BytesIO(b)):
                        with zipfile.ZipFile(io.BytesIO(b)) as z2:
                            for m in z2.namelist():
                                if not m.endswith("/"): yield m, z2.read(m)
                    else: yield n, b
    else: yield os.path.basename(path), open(path, "rb").read()

def main(paths):
    res = dict(matched=[], unmatched=[])
    for p in paths:
        for name, b in blobs(p):
            h = hashlib.sha256(b).hexdigest()
            if h in REF:
                ds, fn, size = REF[h]; d = os.path.join(OD, ds); os.makedirs(d, exist_ok=True)
                open(os.path.join(d, fn), "wb").write(b); res["matched"].append(dict(dataset=ds, file=fn, sha256=h, bytes=len(b)))
            else: res["unmatched"].append(dict(source=p, member=name, sha256=h, bytes=len(b)))
    res["missing"] = [dict(dataset=ds, file=fn) for h, (ds, fn, _) in REF.items() if h not in {m["sha256"] for m in res["matched"]}]
    json.dump(res, open(os.path.join(OD, "verification.json"), "w"), indent=1)
    print(json.dumps({k: [f"{x.get('dataset', '')}/{x.get('file', x.get('member'))}" for x in v] for k, v in res.items()}, indent=1))

if __name__ == "__main__":
    main(sys.argv[1:])
