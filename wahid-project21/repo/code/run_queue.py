"""Run many train_tcn.py configurations as a queue of per-participant processes on one GPU, keeping
`--workers` running at once, then merge per-participant CSVs and predictions into the usual names.

Each line of the job file is: <epochs dir> <out csv> <train_tcn args...>

    python code/run_queue.py jobs.txt --workers 14
"""
import argparse
import glob
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd

PARTS, LOGS = Path("results/_parts"), Path("results/logs")


def expand(job_file):
    tasks, configs = [], []
    for line in Path(job_file).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        epochs, out, *args = shlex.split(line)
        stem = Path(out).with_suffix("").name
        configs.append((out, stem))
        for f in sorted(Path(epochs).glob("sub-*.npz")):
            s = f.stem.replace("sub-", "")
            part = PARTS / f"{stem}_{s}.csv"
            if part.exists():  # resume: skip only if every requested seed is in the part file
                seeds = args[args.index("--seeds") + 1:] if "--seeds" in args else ["0"]
                seeds = [x for x in seeds[:len(seeds)] if x.isdigit()]
                if pd.read_csv(part).seed.nunique() >= len(seeds):
                    continue
                part.unlink()
            cmd = ["python", "-u", "code/train_tcn.py", epochs, "--subjects", s, *args, "--out", str(part)]
            tasks.append((f.stat().st_size, cmd, LOGS / f"{stem}_{s}.log"))
    tasks.sort(key=lambda t: -t[0])  # largest datasets first so they do not finish last
    return tasks, configs


def merge(out, stem):
    parts = sorted(glob.glob(str(PARTS / f"{stem}_*.csv")))
    if not parts:
        return
    pd.concat([pd.read_csv(p) for p in parts]).to_csv(out, index=False)
    for p in parts:
        s = Path(p).stem[len(stem) + 1:]
        for f in glob.glob(str(PARTS / f"{stem}_{s}_sub-*_pred.npy")):
            shutil.move(f, str(Path(out).with_suffix("")) + "_" + Path(f).name[len(stem) + len(s) + 2:])
    print("merged", out, len(parts), "participants", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jobs")
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    PARTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH="code", OMP_NUM_THREADS="2")
    tasks, configs = expand(a.jobs)
    print(f"{len(tasks)} tasks, {a.workers} workers", flush=True)
    running, failed = [], []
    while tasks or running:
        while tasks and len(running) < a.workers:
            _, cmd, log = tasks.pop(0)
            running.append((subprocess.Popen(cmd, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT),
                            log))
        time.sleep(5)
        for p, log in running[:]:
            if p.poll() is not None:
                running.remove((p, log))
                if p.returncode:
                    failed.append(str(log))
                    print("FAILED", log, flush=True)
                else:
                    print("done", log.stem, flush=True)
    for out, stem in configs:
        merge(out, stem)
    print("QUEUE_DONE", "failed:", len(failed), flush=True)


if __name__ == "__main__":
    main()
