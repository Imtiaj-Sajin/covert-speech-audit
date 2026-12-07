"""Download the Chisco imagined-speech EEG dataset (Zhang et al., 2024, Scientific Data) from OpenNeuro.

OpenNeuro ds005170, snapshot 1.1.2, CC0; about 97 GB, 5 participants, 125-channel EEG at 1 kHz,
silent reading followed by imagined speech of Chinese sentences. The file tree is listed through the
OpenNeuro GraphQL API; files are fetched in parallel, resumed if interrupted, and checked against the
listed sizes. Nothing in the dataset is executed.

    python code/download_chisco.py G:/ci_data/chisco_raw [--include sub-01 sub-02 ...]
"""
import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://openneuro.org/crn/graphql"
DS, TAG = "ds005170", "1.1.2"


def query(tree=None):
    files = f'files(tree: "{tree}")' if tree else "files"
    q = '{ snapshot(datasetId: "%s", tag: "%s") { %s { id filename size directory urls } } }' % (DS, TAG, files)
    req = urllib.request.Request(API, data=json.dumps({"query": q}).encode(), headers={"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))["data"]["snapshot"]["files"]


def walk(tree=None, prefix=""):
    for f in query(tree):
        path = f"{prefix}{f['filename']}"
        if f["directory"]:
            yield from walk(f["id"], path + "/")
        else:
            yield path, int(f["size"] or 0), f["urls"][0]


def fetch(item, root):
    path, size, url = item
    dst = root / path
    if dst.exists() and dst.stat().st_size == size:
        return path, "ok"
    dst.parent.mkdir(parents=True, exist_ok=True)
    have = dst.stat().st_size if dst.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=300) as r, open(dst, "ab" if have else "wb") as out:
        while chunk := r.read(1 << 22):
            out.write(chunk)
    return path, "ok" if dst.stat().st_size == size else f"SIZE MISMATCH {dst.stat().st_size} != {size}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--include", nargs="*", help="only paths starting with these (e.g. sub-01)")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    files = list(walk())
    if a.include:
        files = [f for f in files if "/" not in f[0] or any(f[0].startswith(p) for p in a.include)]
    if not a.include or {"sub-01", "sub-02", "sub-03", "sub-04", "sub-05"} <= set(a.include):  # keep the full list
        (a.root / "file_list.json").write_text(json.dumps(files, indent=0))
    print(len(files), "files,", round(sum(f[1] for f in files) / 1e9, 1), "GB", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        for path, status in ex.map(lambda f: fetch(f, a.root), files):
            if status != "ok":
                print(path, status, flush=True)
    bad = [f[0] for f in files if not (a.root / f[0]).exists() or (a.root / f[0]).stat().st_size != f[1]]
    print("incomplete:", bad if bad else "none", flush=True)


if __name__ == "__main__":
    main()
