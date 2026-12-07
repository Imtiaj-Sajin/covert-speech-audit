# Saha 2019 full budget on CPU, started only after ArEEG seed 1 AND v11 MEG overt have finished
export PYTHONUTF8=1
until grep -q "AUDIT_DONE" repo/results/logs/k_audit_ds005262_s1.log && grep -q "V11_DONE" /c/v11run/meg_overt.log; do sleep 60; done
rm -rf results/repro/saha2019_full
.venv/Scripts/python -u -W ignore saha_code/repro_saha2019.py data/karaone --evals A --stages phono --seeds 0 --threads 4 --out results/repro/saha2019_full --tag full > results/repro_saha_full_stdout.log 2>&1
echo "SAHA_DONE exit $?"
