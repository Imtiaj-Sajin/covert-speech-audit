"""Source-space test on Nieto et al. 2022: fsaverage eLORETA -> language/speech ROIs -> frozen v8.

Rules: docs/infomax_plan.md, section SOURCE_NIETO. Per held-out session b, everything fitted here
(noise covariance, hence the inverse; ROI components) uses the other sessions only. One ROI file is
written per b and the unchanged v8.run is applied to it; only its predictions for session b are kept.

    python forward_k_nieto_source.py V8DIR NIETO_DERIV/inner OUTDIR --fsaverage DIR --jobs 3
    python forward_k_nieto_source.py V8DIR NIETO_DERIV/pronounced OUTDIR --fsaverage DIR --jobs 3
    python forward_k_nieto_source.py --selftest --fsaverage DIR        (random data, no v8)
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from sklearn.covariance import ledoit_wolf
from sklearn.metrics import balanced_accuracy_score

ROIS = {"ifg": ["parsopercularis", "parstriangularis"], "vprecentral": ["precentral"],
        "stg": ["superiortemporal"], "smg": ["supramarginal"]}
VENTRAL_Z = 0.040      # m; precentral vertices below this fsaverage height count as ventral
N_COMP = 3             # principal components kept per ROI and hemisphere (8 x 3 = 24 channels)
LAMBDA2 = 1.0 / 9.0
WINDOW = (1.5, 3.5)


def template(fsdir):
    """(subjects_dir, fsaverage folder), downloading the public MNE template if absent."""
    fs = Path(mne.datasets.fetch_fsaverage(subjects_dir=Path(fsdir), verbose=False))
    return fs.parent, fs


def forward_model(ch_names, fsdir):
    subjects_dir, fs = template(fsdir)
    info = mne.create_info(list(ch_names), 200.0, "eeg")
    info.set_montage(mne.channels.make_standard_montage("biosemi128"))
    info = mne.io.RawArray(np.zeros((len(ch_names), 2)), info, verbose=False) \
        .set_eeg_reference(projection=True, verbose=False).info
    fwd = mne.make_forward_solution(info, trans="fsaverage", src=fs / "bem" / "fsaverage-ico-5-src.fif",
                                    bem=fs / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif",
                                    eeg=True, meg=False, verbose=False)
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, verbose=False)
    labels = mne.read_labels_from_annot("fsaverage", "aparc", subjects_dir=subjects_dir, verbose=False)
    by = {l.name: l for l in labels}
    verts = [s["vertno"] for s in fwd["src"]]
    rois = {}
    for hi, hemi in enumerate(("lh", "rh")):
        for roi, parts in ROIS.items():
            v = np.concatenate([by[f"{p}-{hemi}"].vertices for p in parts])
            if roi == "vprecentral":      # height in surface (MRI) coordinates, not the forward's head frame
                v = v[np.concatenate([by[f"{p}-{hemi}"].pos[:, 2] for p in parts]) < VENTRAL_Z]
            rows = np.flatnonzero(np.isin(verts[hi], v)) + (len(verts[0]) if hi else 0)
            assert len(rows) >= N_COMP, (roi, hemi, len(rows))
            rois[f"{roi}-{hemi}"] = rows
    return info, fwd, rois


def inverse_matrix(info, fwd, rest_train):
    """eLORETA kernel (sources x channels) with the noise covariance of the training rest."""
    R = rest_train - rest_train.mean(1, keepdims=True)          # average reference
    S, _ = ledoit_wolf(R.transpose(0, 2, 1).reshape(-1, R.shape[1]).astype(np.float64))
    cov = mne.Covariance(S, info["ch_names"], [], info["projs"], nfree=R.shape[0] * R.shape[2])
    inv = mne.minimum_norm.make_inverse_operator(info, fwd, cov, loose=0.0, depth=None, fixed=True,
                                                 verbose=False)
    ev = mne.EvokedArray(np.eye(len(info["ch_names"])), info, verbose=False)
    return mne.minimum_norm.apply_inverse(ev, inv, LAMBDA2, "eLORETA", verbose=False).data


def roi_operator(K, rois, X_train):
    """(24 x channels): per ROI the first principal components of its training source activity."""
    C = np.einsum("nct,ndt->cd", X_train, X_train, optimize=True)
    out = []
    for rows in rois.values():
        Kr = K[rows]
        _, V = np.linalg.eigh(Kr @ C @ Kr.T)
        out.append(V[:, ::-1][:, :N_COMP].T @ Kr)
    P = np.concatenate(out)
    return P / np.sqrt(np.einsum("kc,cd,kd->k", P, C, P) / (len(X_train) * X_train.shape[-1]))[:, None]


def participant(path, outdir, info, fwd, rois):
    """write one ROI-space file per held-out session."""
    d = np.load(path)
    assert list(d["ch_names"]) == info["ch_names"]
    X = d["X"].astype(np.float64)
    X -= X.mean(1, keepdims=True)
    rest = d["rest"].astype(np.float64)
    rest -= rest.mean(1, keepdims=True)
    for b in np.unique(d["block"]):
        tr, rtr = d["block"] != b, d["rest_block"] != b
        P = roi_operator(inverse_matrix(info, fwd, rest[rtr]), rois, X[tr])
        fold = Path(outdir) / "roi" / f"fold{int(b)}"
        fold.mkdir(parents=True, exist_ok=True)
        np.savez(fold / Path(path).name, X=np.einsum("kc,nct->nkt", P, X).astype(np.float32),
                 rest=np.einsum("kc,nct->nkt", P, rest[rtr]).astype(np.float32),
                 y=d["y"], block=d["block"], times=d["times"],
                 ch_names=np.array([f"{r}-{i}" for r in rois for i in range(N_COMP)]))


def decode(v8dir, path, outdir, tag):
    sys.path.insert(0, v8dir)
    import v8
    name = Path(path).stem
    y_all, p_all = [], []
    for fold in sorted((Path(outdir) / "roi").glob("fold*")):
        b = int(fold.name[4:])
        res = fold / "v8"
        res.mkdir(exist_ok=True)
        v8.run(str(fold / f"{name}.npz"), *WINDOW, "separate", str(res), tag, 10**9)
        d = np.load(res / f"{tag}_{name}.npz")
        m = (d["block"] == b) & d["scored"]
        y_all.append(d["y"][m])
        p_all.append({k: d[k if k == "pool" else f"test_{k}"][m].argmax(1) for k in v8.NAMES + ["pool"]})
    y = np.concatenate(y_all)
    return dict(participant=name, chance=0.25, n=len(y),
                **{k: balanced_accuracy_score(y, np.concatenate([p[k] for p in p_all])) for k in p_all[0]})


def selftest(fsdir):
    rng = np.random.RandomState(0)
    names = mne.channels.make_standard_montage("biosemi128").ch_names
    info, fwd, rois = forward_model(names, fsdir)
    K = inverse_matrix(info, fwd, rng.randn(8, 128, 400))
    P = roi_operator(K, rois, rng.randn(20, 128, 900))
    print("sources x channels", K.shape, "| ROI operator", P.shape, "| finite", np.isfinite(P).all())
    print({k: len(v) for k, v in rois.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("v8dir", nargs="?"); ap.add_argument("epochs", nargs="?"); ap.add_argument("outdir", nargs="?")
    ap.add_argument("--fsaverage", required=True); ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.fsaverage)
    from joblib import Parallel, delayed
    from scipy.stats import wilcoxon
    tag = "k_src_" + Path(a.epochs).name
    out = Path(a.outdir) / tag
    files = sorted(glob.glob(os.path.join(a.epochs, "*.npz")))
    info, fwd, rois = forward_model(np.load(files[0])["ch_names"], a.fsaverage)
    for f in files:
        participant(f, out, info, fwd, rois)
    v8dir = str(Path(a.v8dir).resolve())
    df = pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(decode)(v8dir, f, out, tag) for f in files))
    df.to_csv(out / f"{tag}.csv", index=False)
    p = wilcoxon(df["pool"] - 0.25, alternative="greater").pvalue
    print(f"{tag}: pool {100 * df['pool'].mean():.2f}%  chance 25%  above {(df['pool'] > 0.25).sum()}/{len(df)}  "
          f"one-sided Wilcoxon p = {p:.3g}")


if __name__ == "__main__":
    main()
