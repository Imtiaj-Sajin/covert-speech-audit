"""Recover trial events from the analog trigger channels of the picture-naming recordings.

The three analog lines STIM1-STIM3 (0-5 V) form a 3-bit code. Each trial starts with a
310 ms picture pulse whose code (2-7) identifies the object. A further code-2 pulse follows
about 6.4 s later (marker); the "*" and "**" cues have no triggers and are placed from the
fixed paradigm timing (+2 s and +4 s). Blocks are separated by pauses longer than 9 s
(trials within a block are exactly 8 s apart).
"""
from pathlib import Path

import mne
import numpy as np
import pandas as pd

STIM = ["STIM1", "STIM2", "STIM3"]
THRESHOLD_V = 2.5
MIN_PULSE_S = 0.020
PICTURE_PULSE_S = (0.280, 0.340)
MARKER_LAG_S = (5.9, 7.2)
BLOCK_GAP_S = 9.0
TRIAL_S = 8.0
# Step onsets relative to picture onset (Patashov et al., 2026)
STEPS = {"picture": 0.0, "action": 2.0, "silent": 4.0, "overt": 6.0}


def trigger_pulses(raw):
    """Return (onset_sample, code, duration_samples) for every stable non-zero code."""
    bits = (raw.get_data(picks=STIM) > THRESHOLD_V).astype(int)
    code = bits[0] + 2 * bits[1] + 4 * bits[2]
    change = np.flatnonzero(np.diff(code)) + 1
    bounds = np.r_[0, change, code.size]
    min_len = int(MIN_PULSE_S * raw.info["sfreq"])
    pulses = [(s, code[s], e - s) for s, e in zip(bounds[:-1], bounds[1:])
              if code[s] != 0 and e - s >= min_len]
    return np.array(pulses, dtype=int).reshape(-1, 3)


def picture_events(raw):
    """Return a DataFrame with one row per trial."""
    sf = raw.info["sfreq"]
    pulses = trigger_pulses(raw)
    onset_s = pulses[:, 0] / sf
    dur_s = pulses[:, 2] / sf
    candidate = (dur_s >= PICTURE_PULSE_S[0]) & (dur_s <= PICTURE_PULSE_S[1])

    # A code-2 pulse is a marker if it falls MARKER_LAG_S after the last accepted picture.
    keep, last_picture = [], -np.inf
    for i in np.flatnonzero(candidate):
        lag = onset_s[i] - last_picture
        if pulses[i, 1] == 2 and MARKER_LAG_S[0] <= lag <= MARKER_LAG_S[1]:
            continue
        keep.append(i)
        last_picture = onset_s[i]
    keep = np.array(keep, dtype=int)

    # A code-2 pulse is stray if another picture follows within one trial length, if it comes
    # right after a picture, or if no picture lies within a block gap on either side.
    nxt = np.r_[np.diff(onset_s[keep]), np.inf]
    prv = np.r_[np.inf, np.diff(onset_s[keep])]
    isolated = (prv > BLOCK_GAP_S) & (nxt > BLOCK_GAP_S)
    stray = (pulses[keep, 1] == 2) & ((nxt < TRIAL_S - 0.5) | (prv < 1.0) | isolated)
    pic = pulses[keep[~stray]]
    t = pic[:, 0] / sf
    gap = np.diff(t)
    # Gaps that are an exact multiple of the trial length are missed triggers, not breaks.
    # Observed residuals: missed triggers <= 7 ms, genuine breaks >= 70 ms.
    missed = np.abs(gap - TRIAL_S * np.round(gap / TRIAL_S)) < 0.03
    block = np.r_[0, np.cumsum((gap > BLOCK_GAP_S) & ~missed)]
    df = pd.DataFrame({
        "onset": t,
        "sample": pic[:, 0],
        "object_code": pic[:, 1],
        "block": block + 1,
    })
    df["trial_in_block"] = df.groupby("block").cumcount() + 1
    df["trial"] = np.arange(1, len(df) + 1)
    return df


def speech_onsets(raw, trials, window=(5.0, 7.9)):
    """Lag (s) of the first code-2 pulse after each picture, NaN if none.

    The code-2 "marker" behaves like a voice key: it follows the overt cue by 0.3-0.9 s, its lag
    differs between objects, and it is missing on some trials. It is therefore read as the onset
    of overt naming."""
    sf = raw.info["sfreq"]
    pulses = trigger_pulses(raw)
    on = pulses[pulses[:, 1] == 2, 0] / sf
    lags = np.full(len(trials), np.nan)
    for i, t in enumerate(trials.onset.values):
        m = (on - t > window[0]) & (on - t < window[1])
        if m.any():
            lags[i] = (on[m] - t)[0]
    return lags


def step_events(trials):
    """Expand trials into one row per step, in BIDS events format."""
    rows = []
    for tr in trials.itertuples(index=False):
        for step, offset in STEPS.items():
            rows.append({
                "onset": tr.onset + offset,
                "duration": 2.0,
                "trial_type": f"{step}/obj{int(tr.object_code)}",
                "step": step,
                "object_code": tr.object_code,
                "block": tr.block,
                "trial": tr.trial,
                "trial_in_block": tr.trial_in_block,
                "cue_source": "trigger" if step == "picture" else "paradigm_timing",
            })
    return pd.DataFrame(rows)


def check(trials, name=""):
    """Report counts so that any decoding problem is visible."""
    per_obj = trials.object_code.value_counts().sort_index().to_dict()
    per_block = trials.groupby("block").size().tolist()
    ioi = np.diff(trials.onset)
    regular = np.mean(np.abs(ioi[ioi < BLOCK_GAP_S] - TRIAL_S) < 0.05)
    print(f"{name}: {len(trials)} trials | per object {per_obj} | per block {per_block} | "
          f"8 s spacing {regular:.1%}")


if __name__ == "__main__":
    import sys
    mne.set_log_level("ERROR")
    for path in sys.argv[1:]:
        raw = mne.io.read_raw_fif(path, preload=False)
        check(picture_events(raw), Path(path).name)
