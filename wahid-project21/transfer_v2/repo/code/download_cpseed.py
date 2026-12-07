"""Download the raw EEG of 3M-CPSEED (OpenNeuro ds006465; Ma, Jiang & Jiang 2025, Sci. Data 13:34).

Files are listed from the public OpenNeuro S3 bucket and fetched over HTTPS; the derivatives/ folder
(preprocessed copies) is skipped. Existing files of the right size are not fetched again, so the
script can be rerun to resume.

    python code/download_cpseed.py G:/ci_data/cpseed_raw
"""
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BUCKET = "https://s3.amazonaws.com/openneuro.org"
PREFIX = "ds006465/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def listing():
    token = None
    while True:
        q = {"list-type": "2", "prefix": PREFIX}
        if token:
            q["continuation-token"] = token
        with urllib.request.urlopen(f"{BUCKET}?{urllib.parse.urlencode(q)}", timeout=60) as r:
            root = ET.fromstring(r.read())
        for c in root.findall("s3:Contents", NS):
            yield c.find("s3:Key", NS).text, int(c.find("s3:Size", NS).text)
        if root.find("s3:IsTruncated", NS).text != "true":
            return
        token = root.find("s3:NextContinuationToken", NS).text


def main(out):
    out = Path(out)
    files = [(k, s) for k, s in listing() if "/derivatives/" not in k and not k.endswith("/")]
    total = sum(s for _, s in files)
    print(f"{len(files)} files, {total / 1e9:.2f} GB (derivatives skipped)", flush=True)
    done = 0
    for k, s in files:
        dest = out / k[len(PREFIX):]
        if dest.exists() and dest.stat().st_size == s:
            done += s
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(f"{BUCKET}/{urllib.parse.quote(k)}", tmp)
        tmp.replace(dest)
        done += s
        print(f"{done / 1e9:6.2f}/{total / 1e9:.2f} GB  {k[len(PREFIX):]}", flush=True)
    missing = [k for k, s in files if not ((out / k[len(PREFIX):]).exists() and (out / k[len(PREFIX):]).stat().st_size == s)]
    print("incomplete:", missing or "none")


if __name__ == "__main__":
    main(sys.argv[1])
