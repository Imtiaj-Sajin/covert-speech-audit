"""Multiple-comparison correction for the audit (Holm within each dataset).

Family per dataset: every imagined-speech decoding test under held-out splits that the paper reports
(imagined window and held-out segments, evoked and band-power features, and the control variants of
that dataset: eye channels removed, single sections, causal filter). The fixed-effects permutation
p-values of code/audit.py are Holm-corrected within the family; the random-effects Wilcoxon p-values
are corrected the same way. Checks (C1, C2, C4, the random segment split) are reported as they are.

    python code/audit_corrected.py results/audit_corrected.csv
"""
import sys
from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

FAMILIES = {
    "MEG": ["meg_evoked", "meg_bandpower"],
    "Nieto": ["nieto_evoked", "nieto_bandpower", "nieto_eogfree_evoked", "nieto_eogfree_bandpower"],
    "FEIS": ["feis_evoked", "feis_bandpower", "feis_causal_bandpower"],
    "KaraOne": ["karaone_evoked", "karaone_bandpower", "karaone_causal_bandpower", "karaone_eogfree_bandpower",
                "karaone_phonemes_bandpower", "karaone_words_bandpower", "karaone_eogfree_phonemes_bandpower",
                "karaone_eogfree_words_bandpower", "karaone_eogfree_evoked", "karaone_eogfree_phonemes_evoked",
                "karaone_eogfree_words_evoked"],
    "Chisco": ["chisco_evoked", "chisco_bandpower"],
}
TESTS = ["imagined", "segments, block"]


def main(out):
    rows = []
    for fam, stems in FAMILIES.items():
        parts = [pd.read_csv(f"results/audit_{s}.csv") for s in stems if Path(f"results/audit_{s}.csv").exists()]
        d = pd.concat(parts)
        d = d[d.analysis.isin(TESTS)].copy()
        d["family"] = fam
        d["p_perm_holm"] = multipletests(d.p_perm, method="holm")[1]
        d["p_wilcoxon_holm"] = multipletests(d.p_wilcoxon, method="holm")[1]
        rows.append(d)
    df = pd.concat(rows)
    df.to_csv(out, index=False)
    print(df[["family", "dataset", "analysis", "mean", "n_sig", "n", "p_perm", "p_perm_holm", "p_wilcoxon",
              "p_wilcoxon_holm"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
