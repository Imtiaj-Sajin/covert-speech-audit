#!/usr/bin/env bash
# Classical baselines on Nieto et al. 2022 (leave-one-session-out), action interval 1.5-3.5 s from cue.
export PYTHONPATH=code
N=E:/ci_data/nieto_deriv
for c in pronounced inner visualized; do
  python -W ignore code/benchmark_classical.py $N/$c --onset 1.5 --full 0,2 --tag nieto_$c --jobs 3
done
echo NIETO_CLASSICAL_DONE
