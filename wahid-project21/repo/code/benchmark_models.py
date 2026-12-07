"""Model registry of the decoder benchmark (docs/benchmark_plan.md).

TASK: braindecode 1.8.1 models trained from scratch; FOUNDATION: models with published pretrained weights.
`build(name, n_chans, n_outputs, n_times, sfreq, chs_info)` returns a torch module mapping
(batch x channels x time) to class scores, or raises if the model cannot be built for that input.

    python code/benchmark_models.py      # dry run: which models build and run on our input shapes
"""
import inspect

import braindecode.models as bm
import mne
import numpy as np
import torch

# not trial-wise (channels x time) classifiers: sleep staging, EMG/pose, base classes, foundation-model
# variants handled separately, models for a fixed montage
EXCLUDE = {"AttnSleep", "DeepSleepNet", "SleepStagerBlanco2020", "SleepStagerChambon2018", "USleep",
           "EMG2QwertyNet", "VEMG2Pose", "NeuroPose", "MetaNeuromotorHand", "SensingDynamics",
           "EEGModuleMixin", "BrainModule", "InterpolatedBENDR", "InterpolatedBIOT", "InterpolatedEEGPT",
           "InterpolatedLaBraM", "InterpolatedSignalJEPA", "SignalJEPA_Contextual", "SignalJEPA_PostLocal",
           "SignalJEPA_PreLocal", "EEGSym"}
FOUNDATION = {  # name -> (hub id, sampling rate of pretraining)
    "Labram": ("braindecode/labram-pretrained", 200.0),
    "CBraMod": ("braindecode/cbramod-pretrained", 200.0),
    "EEGPT": ("braindecode/eegpt-pretrained", 256.0),
    "BIOT": ("braindecode/biot-pretrained-six-datasets-18chs", 200.0),
    "BENDR": ("braindecode/braindecode-bendr", 256.0),
    "SignalJEPA": ("braindecode/signal-jepa", 128.0),
    "CodeBrain": ("braindecode/codebrain-pretrained", 200.0),
    "EEGDINO": ("braindecode/eegdino-small-pretrained", 200.0),
}
FOUNDATION_NO_WEIGHTS = {"REVE", "LUNA", "ZUNA"}


def task_models():
    out = []
    for n, o in inspect.getmembers(bm, inspect.isclass):
        if o.__module__.startswith("braindecode.models") and n[0].isupper() and n not in EXCLUDE \
                and n not in FOUNDATION and n not in FOUNDATION_NO_WEIGHTS:
            out.append(n)
    return out


def chs_info_eeg(names):
    """Channel info with standard 10-05 positions (names matched case-insensitively)."""
    m = mne.channels.make_standard_montage("standard_1005")
    low = {n.lower(): n for n in m.ch_names}
    pos = m.get_positions()["ch_pos"]
    info = []
    for n in names:
        std = low.get(str(n).lower(), str(n))
        loc = np.zeros(12)
        if std in pos:
            loc[:3] = pos[std]
        info.append({"ch_name": std, "loc": loc, "kind": "eeg"})
    return info


def hub_state(hub):
    """State dict of a hub checkpoint (already in the local cache)."""
    from pathlib import Path
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download(hub))
    st = sorted(root.rglob("*.safetensors"))
    if st:
        from safetensors.torch import load_file
        return load_file(str(st[0]))
    return torch.load(str(sorted(root.rglob("*.bin"))[0]), map_location="cpu", weights_only=True)


def load_partial(net, state):
    """Copy every pretrained tensor whose shape fits; positional/temporal tables are sliced to the input
    length; the task head and channel-index buffers stay as initialised. Returns the fraction loaded."""
    own = net.state_dict()
    new, n = {}, 0
    for k, v in state.items():
        if k not in own:
            continue
        if own[k].shape == v.shape:
            new[k] = v
        elif own[k].dim() == v.dim() and all(a <= b for a, b in zip(own[k].shape, v.shape)) \
                and any(s in k for s in ("temporal_embed", "pos_embed", "time_embed")):
            new[k] = v[tuple(slice(0, a) for a in own[k].shape)]
        else:
            continue
        n += own[k].numel()
    net.load_state_dict(new, strict=False)
    return n / sum(v.numel() for v in own.values())


def build_class(cls_name, hub, n_chans, n_outputs, n_times, sfreq, chs_info):
    """A foundation model with its pretrained weights; tensors whose shape depends on the input
    (temporal table, channel ids) are loaded where they fit."""
    cls = getattr(bm, cls_name)
    params = inspect.signature(cls.__init__).parameters
    kw = {k: v for k, v in dict(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, sfreq=sfreq,
                                chs_info=chs_info).items() if k in params}
    try:
        return cls.from_pretrained(hub, **kw)
    except RuntimeError:
        net = cls(**kw)
        net.pretrained_fraction = load_partial(net, hub_state(hub))
        return net


def build(name, n_chans, n_outputs, n_times, sfreq, chs_info=None, pretrained=False):
    cls = getattr(bm, name.split(":")[0])
    kw = dict(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, sfreq=sfreq)
    params = inspect.signature(cls.__init__).parameters
    if "chs_info" in params and chs_info is not None:
        kw["chs_info"] = chs_info
    kw = {k: v for k, v in kw.items() if k in params}
    if pretrained:
        hub = FOUNDATION[name][0]
        try:
            return cls.from_pretrained(hub, **kw)
        except RuntimeError:  # shapes that depend on the input (temporal table, channel ids): load what fits
            net = cls(**kw)
            net.pretrained_fraction = load_partial(net, hub_state(hub))
            return net
    return cls(**kw)


def dry_run():
    rng = np.random.RandomState(0)
    shapes = {"MEG (64 ch, 2 s, 200 Hz)": (64, 400, 200.0, None, 6),
              "KaraOne (62 ch, 2 s, 200 Hz)": (62, 400, 200.0, "eeg", 11)}
    karaone_names = list(np.load("G:/ci_data/karaone_deriv/karaone/sub-MM05.npz", mmap_mode="r")["ch_names"])
    for title, (c, t, sf, kind, k) in shapes.items():
        ok, bad = [], []
        for n in task_models():
            try:
                net = build(n, c, k, t, sf, chs_info_eeg(karaone_names) if kind else None).eval()
                with torch.no_grad():
                    out = net(torch.tensor(rng.randn(2, c, t), dtype=torch.float32))
                assert out.shape[-1] == k, out.shape
                ok.append(n)
            except Exception as e:  # noqa: BLE001
                bad.append(f"{n}: {type(e).__name__}: {str(e)[:70]}")
        print(f"\n{title}: {len(ok)} build and run\n  " + ", ".join(ok))
        print("  not applicable:\n   " + "\n   ".join(bad))


if __name__ == "__main__":
    dry_run()
