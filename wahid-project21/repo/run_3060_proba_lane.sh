#!/bin/sh
# Deep-net benchmark, one GPU stream; rerunning resumes.
cd "$(dirname "$0")"
export PYTHONPATH=code PYTHONUTF8=1
run() { tag=$3; ../.venv/Scripts/python -u code/benchmark_run_proba.py "$1" --onset "$2" --full 0,2 --tag "$tag" --models task $4 --out results/bench/${tag}_3060p.csv >> results/logs/${tag}_3060p.log 2>&1; echo "$tag exit $?"; }
run ../data/meg_epochs 6 meg_overt
run ../data/karaone 5.05 karaone_overt --eeg
run ../data/meg_epochs 0 meg_picture
run ../data/karaone -2 karaone_prompt --eeg
