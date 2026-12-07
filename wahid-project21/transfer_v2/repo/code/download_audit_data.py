"""Download the two EEG corpora added for the audit paper (paper_jne/): FEIS and KaraOne.

FEIS (Wellington & Clayton, 2019), Zenodo 10.5281/zenodo.3554128, ODC-BY, one 1.6 GB archive,
checked against the MD5 published on the record. KaraOne (Zhao & Rudzicz, 2015), University of
Toronto, free for academic (non-profit) use with citation, 14 archives, 24 GB in total.
Each dataset goes into its own new directory; nothing in the archives is executed. Extraction:
FEIS with unzip, KaraOne with code/run_karaone.sh (only the .cnt, epoch_inds.mat and labels.txt
files are needed). The MEG and Nieto data are fetched by code/download_data.py and code/download_nieto.py.

    python code/download_audit_data.py G:/ci_data
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

FEIS = ("https://zenodo.org/records/3554128/files/scottwellington/FEIS-v1.1.zip?download=1",
        "9e7d74253e3c14d090dd076288383a42")
KARAONE = "https://www.cs.toronto.edu/~complingweb/data/karaOne/{}.tar.bz2"
KARAONE_IDS = ["MM05", "MM08", "MM09", "MM10", "MM11", "MM12", "MM14", "MM15", "MM16", "MM18", "MM19", "MM20",
               "MM21", "P02"]


def fetch(url, dst):
    if dst.exists():
        print("exists", dst)
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dst)
    print("downloaded", dst)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(root):
    root = Path(root)
    feis = root / "feis_raw"
    feis.mkdir(parents=True, exist_ok=True)
    fetch(FEIS[0], feis / "FEIS-v1.1.zip")
    assert md5(feis / "FEIS-v1.1.zip") == FEIS[1], "FEIS checksum mismatch"
    kara = root / "karaone_raw"
    kara.mkdir(parents=True, exist_ok=True)
    for s in KARAONE_IDS:
        fetch(KARAONE.format(s), kara / f"{s}.tar.bz2")


if __name__ == "__main__":
    main(sys.argv[1])
