#!/usr/bin/env bash
# The audit analyses used in the paper that follow the time-locked runs of code/run_audit_all.sh,
# run as two parallel streams: KaraOne band power (heavy) and the other datasets, then the
# summaries. KaraOne control variants are used with band-power features only.
#   bash code/run_audit_rest.sh
set -e
K=G:/ci_data/karaone_deriv
WK="imagined=0,5 stimulus=-2,0 overt=5.05,7.05 rest=-7,-2"
WF="imagined=0,5 stimulus=-6,-1 overt=5,10 rest=10,15 prepare=-1,0"
WN="imagined=1.5,3.5 stimulus=0,1.5 rest=-0.5,0"
WM="imagined=4,6 stimulus=0,2 action=2,4 overt=6,8 rest=-0.5,0"
(
  for v in karaone karaone_causal karaone_eog karaone_eogfree karaone_phonemes karaone_words karaone_eogfree_phonemes karaone_eogfree_words; do
    python code/audit.py $K/$v --name $v --features bandpower --win $WK --jobs 10
  done
  python code/sensitivity_audit.py $K/karaone --name karaone --win 0 5 --jobs 10
  python code/sensitivity_audit.py $K/karaone_eogfree_words --name karaone_words --win 0 5 --jobs 10
  echo STREAM_K_DONE
) > results/logs/run_audit_rest_k.txt 2>&1 &
(
  python code/audit.py derivatives/epochs --name meg --features bandpower --win $WM --jobs 6
  for v in nieto nieto_eog nieto_eogfree; do
    python code/audit.py derivatives/$v --name $v --features bandpower --win $WN --jobs 6
  done
  python code/audit.py derivatives/feis --name feis --features bandpower --win $WF --jobs 6
  python code/audit.py derivatives/feis_causal --name feis_causal --features bandpower --win $WF --jobs 6
  python code/karaone_tasks.py $K/karaone --out results/karaone_tasks.csv
  python code/karaone_tasks.py $K/karaone_causal --out results/karaone_tasks_causal.csv
  python code/sensitivity_audit.py derivatives/feis --name feis --win 0 5 --jobs 6
  python code/sensitivity_audit.py derivatives/nieto --name nieto --win 1.5 3.5 --jobs 6
  echo STREAM_O_DONE
) > results/logs/run_audit_rest_o.txt 2>&1 &
wait
python code/audit_corrected.py results/audit_corrected.csv
python code/make_audit_figure.py paper_jne/fig_summary.pdf
python code/make_karaone_figure.py paper_jne/fig_karaone.pdf
python code/make_protocol_figure.py paper_jne/fig_protocol.pdf
echo AUDIT_REST_DONE
