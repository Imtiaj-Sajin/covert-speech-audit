"""Apply a saved fold checkpoint to epochs and print predicted classes.

The checkpoint holds the decoder weights and every fitted preprocessing step (good channels,
robust centring and scaling, rejection threshold, articulation projector), so new data are
transformed exactly as the training data were.

    python code/predict.py G:/ci_data/checkpoints/meg_full/sub-1004_seed0_block1.pt \
        derivatives/epochs/sub-1004.npz --block 1
"""
import argparse

import numpy as np
import torch

import folds
import model as M
from train_tcn import SHIFT, center, window_padded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("epochs", help="epoch cache (.npz) with X, times, y, block")
    parser.add_argument("--block", type=int, help="only trials of this block (e.g. the held-out one)")
    args = parser.parse_args()

    ck = torch.load(args.checkpoint, weights_only=False)
    d = folds.load(args.epochs)
    sel = np.ones(len(d["y"]), bool) if args.block is None else d["block"] == args.block
    # cut the window exactly as in training (padded window, then central n_out samples), which
    # matters when the window reaches the end of the epoch
    folds.WINDOWS["_ckpt"] = tuple(ck["window"])
    X = center(torch.tensor(window_padded(d["X"][sel], d["times"], "_ckpt", SHIFT)), ck["n_out"]).numpy()
    X = ((X[:, ck["good_channels"]] - ck["center"]) / ck["scale"]).astype(np.float32)
    keep = np.ptp(X, axis=2).max(axis=1) <= ck["reject_threshold"]
    if ck["projector"] is not None:
        X = np.einsum("cd,ndt->nct", ck["projector"], X).astype(np.float32)

    net = M.ConfoundInvariantDecoder(X.shape[1], ck["n_classes"], ck["n_runs"], 5, arch=ck["arch"],
                                     **({"n_times": ck["n_out"]} if ck["arch"] != "tcn" else {}),
                                     **ck.get("enc_kw", {}))
    net.load_state_dict(ck["state_dict"])
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(X[keep]))[1].argmax(1).numpy()
    y = d["y"][sel][keep] - d["y"].min()
    print(f"{keep.sum()} trials kept; accuracy {np.mean(pred == y):.3f}; predictions: {pred.tolist()}")


if __name__ == "__main__":
    main()
