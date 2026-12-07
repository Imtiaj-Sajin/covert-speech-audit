"""AnchorNet: a deep network that starts AT the closed-form machine-learning solution and learns from there.

Observation (results/bench): on small EEG/MEG word datasets, shrinkage LDA / covariance pipelines beat
deep networks. Why: with 20-40 trials per class, a randomly initialised network spends its data finding
what the closed-form estimators get for free (the class means, the noise covariance, the discriminative
subspace). AnchorNet transfers that solution into the network instead of asking it to rediscover it:

  branch E (first-order, evoked)   whitened 50 Hz data -> spatial projection P (init: SVD of class means)
                                   -> 100 ms bins -> linear head (init: shrinkage-LDA weights)
  branch Q (second-order, power)   band-passed 200 Hz data, 7 bands -> per-band spatial filters V_b
                                   (init: top eigenvectors of sum_w (M_w - I)^2, the second-moment
                                   divergence) -> log-variance in sub-windows -> linear head (init: LDA)
  output                           log-softmax(E) + log-softmax(Q), i.e. the product of the two experts
                                   (sample mean and covariance are independent given the word)

At epoch 0 the network IS the two LDA experts. Training (cross-entropy, label smoothing) moves every
weight, with an L2 penalty towards the initial weights (L2-SP), and stops at the epoch with the lowest
loss on an inner held-out block; if no epoch beats the initial solution, the initial solution is returned.

Usage:
    python -W ignore code/anchornet.py EPOCHS OUT.csv --window 6:8 --rest separate [--devmax 8]
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score

import forward_decoder as fd
import forward_v4 as v4
import forward_v6 as v6

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
K_E, K_Q, NSUB = 16, 6, 4
EPOCHS = int(os.environ.get("AN_EPOCHS", 150))
LR = float(os.environ.get("AN_LR", 3e-3))
L2SP = float(os.environ.get("AN_L2SP", 1e-2))
SMOOTH = 0.1
BRANCHES = os.environ.get("AN_BRANCHES", "EQ")


def band_data(X, times, t0, t1):
    fs = 1 / np.median(np.diff(times))
    m = (times >= t0 - 1e-9) & (times < t1 - 1e-9)
    X = X / np.std(X[..., m].astype(np.float64))           # MEG values ~1e-23 underflow in float32
    out = []
    for lo, hi in v6.BANDS6:
        sos = butter(4, [lo, min(hi, 0.45 * fs)], btype="band", fs=fs, output="sos")
        out.append(np.concatenate([sosfiltfilt(sos, X[i:i + 50].astype(np.float64), axis=-1)[..., m]
                                   for i in range(0, len(X), 50)]).astype(np.float32))
    B = np.stack(out, 1)                                   # (n, bands, ch, T)
    return B / B.std(axis=(0, 2, 3), keepdims=True)


def lda_init(Ftr, ytr):
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-8
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit((Ftr - mu) / sd, ytr)
    return mu, sd, lda.coef_, lda.intercept_


class AnchorNet(nn.Module):
    def __init__(self, S, B, y, tr):
        super().__init__()
        classes = np.unique(y[tr])
        self.C = len(classes)
        self.nb = int(0.1 * fd.FS_OUT)
        # branch E
        P = v4.project(S[tr], y[tr], min(K_E, S.shape[1]))
        self.P = nn.Parameter(torch.tensor(P, dtype=torch.float32))
        FE = self._efeat_np(P, S[tr])
        mu, sd, W, b = lda_init(FE, y[tr])
        self.register_buffer("e_mu", torch.tensor(mu, dtype=torch.float32))
        self.register_buffer("e_sd", torch.tensor(sd, dtype=torch.float32))
        self.e_head = nn.Linear(W.shape[1], self.C)
        self.e_head.weight.data = torch.tensor(W, dtype=torch.float32)
        self.e_head.bias.data = torch.tensor(b, dtype=torch.float32)
        # branch Q
        Vs = []
        for bi in range(B.shape[1]):
            Xb = B[tr, bi]
            Cb = np.einsum("nct,ndt->ncd", Xb, Xb) / Xb.shape[-1]
            m = v6.Wishart(1.0, min(K_Q, Cb.shape[-1])).fit(Cb, y[tr])
            Vs.append((m.W @ m.V).T)                       # (k, ch): whitening then divergence subspace
        self.V = nn.Parameter(torch.tensor(np.stack(Vs), dtype=torch.float32))   # (bands, k, ch)
        FQ = self._qfeat(torch.tensor(B[tr]), self.V.detach().cpu()).numpy()
        mu, sd, W, b = lda_init(FQ, y[tr])
        self.register_buffer("q_mu", torch.tensor(mu, dtype=torch.float32))
        self.register_buffer("q_sd", torch.tensor(sd, dtype=torch.float32))
        self.q_head = nn.Linear(W.shape[1], self.C)
        self.q_head.weight.data = torch.tensor(W, dtype=torch.float32)
        self.q_head.bias.data = torch.tensor(b, dtype=torch.float32)
        self.init = [p.detach().clone() for p in self.parameters()]

    def _efeat_np(self, P, S):
        Z = np.einsum("kc,nct->nkt", P, S)
        T = Z.shape[-1] // self.nb * self.nb
        return Z[..., :T].reshape(len(Z), Z.shape[1], -1, self.nb).mean(-1).reshape(len(Z), -1)

    def _efeat(self, S):
        Z = torch.einsum("kc,nct->nkt", self.P, S)
        T = Z.shape[-1] // self.nb * self.nb
        return Z[..., :T].reshape(len(Z), Z.shape[1], -1, self.nb).mean(-1).reshape(len(Z), -1)

    @staticmethod
    def _qfeat(B, V):
        Z = torch.einsum("bkc,nbct->nbkt", V, B)
        T = Z.shape[-1] // NSUB * NSUB
        P = (Z[..., :T] ** 2).reshape(*Z.shape[:3], NSUB, -1).mean(-1)
        return torch.log(P + 1e-6).reshape(len(Z), -1)

    def forward(self, S, B):
        out = 0
        if "E" in BRANCHES:
            out = out + F.log_softmax(self.e_head((self._efeat(S) - self.e_mu) / self.e_sd), 1)
        if "Q" in BRANCHES:
            out = out + F.log_softmax(self.q_head((self._qfeat(B, self.V) - self.q_mu) / self.q_sd), 1)
        return out

    def l2sp(self):
        return sum(((p - p0) ** 2).sum() for p, p0 in zip(self.parameters(), self.init))


def train_predict(S, B, y, block, tr, te):
    """tr/te boolean masks. The last training block is the inner validation block for early stopping;
    the network is then refitted on all training blocks for the chosen number of epochs."""
    classes = np.unique(y[tr])
    yi = np.searchsorted(classes, y)
    vb = np.unique(block[tr])[-1]
    itr, iva = tr & (block != vb), tr & (block == vb)

    def fit(mask, n_ep, val=None):
        torch.manual_seed(0)
        net = AnchorNet(S, B, y, mask).to(DEV)
        net.init = [p.to(DEV) for p in net.init]
        St, Bt = torch.tensor(S[mask], device=DEV), torch.tensor(B[mask], device=DEV)
        yt = torch.tensor(yi[mask], device=DEV)
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        hist = []
        if val is not None:
            Sv, Bv = torch.tensor(S[val], device=DEV), torch.tensor(B[val], device=DEV)
            yv = torch.tensor(yi[val], device=DEV)
        for ep in range(n_ep + 1):
            if val is not None:
                net.eval()
                with torch.no_grad():
                    lv = F.nll_loss(net(Sv, Bv), yv).item()
                hist.append(lv)
            if ep == n_ep:
                break
            net.train()
            perm = torch.randperm(len(yt), device=DEV)
            for i in range(0, len(perm), 32):
                j = perm[i:i + 32]
                lp = net(St[j], Bt[j])
                loss = (1 - SMOOTH) * F.nll_loss(lp, yt[j]) - SMOOTH * lp.mean() + L2SP * net.l2sp()
                opt.zero_grad(); loss.backward(); opt.step()
        return net, hist

    _, hist = fit(itr, EPOCHS, iva)
    best = int(np.argmin(hist))
    net, _ = fit(tr, best)
    net.eval()
    with torch.no_grad():
        lp = net(torch.tensor(S[te], device=DEV), torch.tensor(B[te], device=DEV)).cpu().numpy()
    return classes[lp.argmax(1)], best


def run(path, t0, t1, rest, devmax):
    X, y, block, times, S = v6.load(path, t0, t1, rest)
    S = S.astype(np.float32)
    B = band_data(X, times, t0, t1)
    dev = block <= devmax if devmax else np.ones(len(y), bool)
    pred = np.empty_like(y)
    eps = []
    for b in np.unique(block[dev]):
        tr, te = dev & (block != b), block == b
        pred[te], ep = train_predict(S, B, y, block, tr, te)
        eps.append(ep)
    row = dict(participant=Path(path).stem, bacc=balanced_accuracy_score(y[dev], pred[dev]),
               acc=float((pred[dev] == y[dev]).mean()), chance=1 / len(np.unique(y)),
               n=int(dev.sum()), mean_epochs=float(np.mean(eps)))
    print(row, flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs"); ap.add_argument("out")
    ap.add_argument("--window", required=True); ap.add_argument("--rest", required=True)
    ap.add_argument("--devmax", type=int, default=0)
    a = ap.parse_args()
    t0, t1 = (float(v) for v in a.window.split(":"))
    rows = [run(f, t0, t1, a.rest, a.devmax) for f in sorted(glob.glob(os.path.join(a.epochs, "*.npz")))]
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(f"balanced {100 * df.bacc.mean():.1f}%  chance {100 * df.chance.mean():.1f}%  "
          f"above {(df.bacc > df.chance).sum()}/{len(df)}  epochs {df.mean_epochs.mean():.1f}")


if __name__ == "__main__":
    main()
