"""Download the parts of MegNIST (Kwon et al., 2026; huggingface.co/datasets/pnpl/MegNIST,
CC BY-NC 4.0) needed for external validation: preprocessed epochs, preprocessed continuous
recordings (for off-window checks and EOG), events and channel files (about 10 GB).

    python code/download_megnist.py G:/ci_data/megnist
"""
import sys

from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="pnpl/MegNIST", repo_type="dataset", local_dir=sys.argv[1],
    allow_patterns=["*_proc-bads+headpos+sss+notch+bp+ds_epo.fif",
                    "*_proc-bads+headpos+sss+notch+bp+ds_meg.fif",
                    "sub-0/ses-*/meg/*_events.tsv", "sub-0/ses-*/meg/*_channels.tsv",
                    "dataset_description.json", "README.md"])
print("done", path)
