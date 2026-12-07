"""Download the MEG picture-naming dataset (Patashov, Zenodo 10.5281/zenodo.15789569).

Files are fetched from Zenodo, verified against the published MD5 checksums, and
extracted into one folder per participant. About 4.6 GB is downloaded.

Usage:
    python code/download_data.py [--out data/zenodo_15789569]
"""
import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

RECORD = "15789569"
API = f"https://zenodo.org/api/records/{RECORD}"


def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/zenodo_15789569", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(API, timeout=60) as r:
        files = json.load(r)["files"]

    for f in files:
        name, expected = f["key"], f["checksum"].split(":", 1)[1]
        target = args.out / name
        if not (target.exists() and md5sum(target) == expected):
            print(f"downloading {name} ({f['size'] / 1e6:.0f} MB)")
            urllib.request.urlretrieve(f["links"]["self"], target)
        if md5sum(target) != expected:
            raise RuntimeError(f"checksum mismatch for {name}")
        print(f"verified {name}")

        dest = args.out / "raw"
        with zipfile.ZipFile(target) as z:
            for member in z.namelist():
                if Path(member).is_absolute() or ".." in Path(member).parts:
                    raise RuntimeError(f"unsafe path in {name}: {member}")
            z.extractall(dest)

    print("done:", args.out.resolve())


if __name__ == "__main__":
    main()
