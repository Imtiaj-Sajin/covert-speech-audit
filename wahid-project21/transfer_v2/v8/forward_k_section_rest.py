"""Within-section imagined-speech decoding: REST CONTROL: window -7:-2 s (the 5 s right before the prompt), same sections.

Writes one subset file per participant and section, then runs the unchanged v8.py on each section, so every
fit and test stays inside one section. Run from this folder:

    python forward_k_section.py ../../data/karaone ../section_data ../out_v8 ../logs
"""
import glob
import subprocess
import sys
from pathlib import Path

import numpy as np

WORDS = {"pat", "pot", "knew", "gnaw"}

src, sub, out, logs = (Path(a) for a in sys.argv[1:5])
for f in sorted(glob.glob(str(src / "sub-*.npz"))):
    d = np.load(f)
    y = d["y"]
    names = d["labels"][np.searchsorted(np.unique(y), y)]
    assert len(np.unique(y)) == len(d["labels"]) == 11
    word = np.isin(names, list(WORDS))
    for tag, m, k in (("phonemes", ~word, 7), ("words", word, 4)):
        assert len(np.unique(y[m])) == k and len(np.unique(d["block"][m])) == 5, (f, tag)
        (sub / tag).mkdir(parents=True, exist_ok=True)
        np.savez(sub / tag / Path(f).name, X=d["X"][m], y=y[m], block=d["block"][m], times=d["times"],
                 ch_names=d["ch_names"], labels=d["labels"])

for tag in ("phonemes", "words"):
    name = f"karaone_prerest_{tag}"
    with open(logs / f"{name}.log", "w") as log:
        r = subprocess.run([sys.executable, "-u", "-W", "ignore", "v8.py", str(sub / tag), str(out), name,
                            "--window=-7:-2", "--rest=-7:-2", "--jobs", "6"], stdout=log, stderr=subprocess.STDOUT)
    text = (logs / f"{name}.log").read_text()
    print("STEP", name, "exit", r.returncode, flush=True)
    print(text[text.find("\nchance"):], flush=True)
