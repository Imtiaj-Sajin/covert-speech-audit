"""Ocular and drift controls for KaraOne (audit).

From the prepared epochs (code/prepare_karaone.py) writes:
  <root>/karaone_eogfree      EEG with VEO and HEO regressed out (least squares, one set of weights per
                              participant fitted on the windows before overt speech; label-free)
  <root>/karaone_phonemes     trials of the first section only (7 phoneme/syllable prompts)
  <root>/karaone_words        trials of the second section only (4 words)
  <root>/karaone_eogfree_phonemes, _words   the same with the EOG regressed out
Within one section the time of recording is no longer confounded with the prompt set.

    python code/karaone_controls.py G:/ci_data/karaone_deriv
"""
import sys
from pathlib import Path

import numpy as np


def main(root):
    root = Path(root)
    outs = {k: root / k for k in ("karaone_eogfree", "karaone_phonemes", "karaone_words",
                                  "karaone_eogfree_phonemes", "karaone_eogfree_words")}
    for o in outs.values():
        o.mkdir(parents=True, exist_ok=True)
    for f in sorted((root / "karaone").glob("sub-*.npz")):
        d = dict(np.load(f))
        e = np.load(root / "karaone_eog" / f.name)
        assert np.array_equal(d["y"], e["y"])
        X, E = d["X"].astype(np.float64), e["X"].astype(np.float64)
        # weights fitted on the rest, prompt and imagined windows only (-7 to 5 s), so that overt speech,
        # with its muscle activity on the EOG leads, does not dominate them; applied to the whole epoch
        fit = d["times"] < 5.0
        Xf = X[..., fit].transpose(1, 0, 2).reshape(X.shape[1], -1)
        Ef = E[..., fit].transpose(1, 0, 2).reshape(E.shape[1], -1)
        mx, me = Xf.mean(1, keepdims=True), Ef.mean(1, keepdims=True)
        B = np.linalg.lstsq((Ef - me).T, (Xf - mx).T, rcond=None)[0]
        clean = (X - np.einsum("ec,net->nct", B, E - me[None])).astype(np.float32)
        c = dict(d, X=clean)
        np.savez(outs["karaone_eogfree"] / f.name, **c)
        word = np.array([not n.startswith("/") for n in d["labels"][d["y"]]])
        for sec, mask in (("phonemes", ~word), ("words", word)):
            for base, src in (("karaone", d), ("karaone_eogfree", c)):
                names = np.unique(src["labels"][src["y"][mask]])
                y = np.searchsorted(names, src["labels"][src["y"][mask]])
                np.savez(outs[f"{base}_{sec}"] / f.name, X=src["X"][mask], y=y, block=src["block"][mask],
                         times=src["times"], labels=names)
        print(f.stem, X.shape, "phonemes", (~word).sum(), "words", word.sum(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
