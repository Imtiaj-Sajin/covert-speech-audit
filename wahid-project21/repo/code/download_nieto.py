"""Download the preprocessed epochs of the inner-speech EEG dataset of Nieto et al. (2022),
OpenNeuro ds003626 v2.1.2 (CC0): EEG, external EOG/EMG and baseline epochs plus event files for
10 participants x 3 sessions (about 7.7 GB). Files are checked against the sizes reported by
OpenNeuro.

    python code/download_nieto.py G:/ci_data/nieto_ds003626
"""
import json
import sys
import urllib.request
from pathlib import Path

API = "https://openneuro.org/api/graphql"
DATASET, TAG = "ds003626", "2.1.2"
KEEP = ("_eeg-epo.fif", "_exg-epo.fif", "_baseline-epo.fif", "_events.dat")


def ls(tree=None):
    q = ('{ snapshot(datasetId:"%s", tag:"%s") { files(tree:%s){ id filename size directory urls } } }'
         % (DATASET, TAG, json.dumps(tree) if tree else "null"))
    req = urllib.request.Request(API, data=json.dumps({"query": q}).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))["data"]["snapshot"]["files"]


def walk(tree, prefix):
    for f in ls(tree):
        path = f"{prefix}/{f['filename']}"
        if f["directory"]:
            yield from walk(f["id"], path)
        else:
            yield path, f


def main():
    out = Path(sys.argv[1])
    root = [f for f in ls() if f["filename"] == "derivatives"][0]
    for rel, f in walk(root["id"], "derivatives"):
        if not rel.endswith(KEEP):
            continue
        target = out / rel
        if target.exists() and target.stat().st_size == f["size"]:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f["urls"][0], target)
        if target.stat().st_size != f["size"]:
            raise RuntimeError(f"size mismatch: {rel}")
        print("ok", rel, flush=True)
    print("done")


if __name__ == "__main__":
    main()
