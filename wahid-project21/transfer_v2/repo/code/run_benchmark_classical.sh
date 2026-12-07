#!/usr/bin/env bash
# Classical and Riemannian baselines of the decoder benchmark (CPU).
export PYTHONPATH=code
K=G:/ci_data/karaone_deriv/karaone
R() { python code/benchmark_classical.py "$@" --jobs 5; }
R derivatives/epochs --onset 0 --full 0,2 --tag meg_picture
R derivatives/epochs --onset 6 --full 0,2 --tag meg_overt
R $K --onset 5.05 --full 0,2 --tag karaone_overt
R $K --onset -2 --full 0,2 --tag karaone_prompt
echo CLASSICAL_ALL_DONE
