#!/usr/bin/env bash
# Every analysis of the audit paper, in order (after the data are prepared):
#   bash code/run_audit_all.sh
set -e
K=G:/ci_data/karaone_deriv
WK="imagined=0,5 stimulus=-2,0 overt=5.05,7.05 rest=-7,-2"
WF="imagined=0,5 stimulus=-6,-1 overt=5,10 rest=10,15 prepare=-1,0"
WN="imagined=1.5,3.5 stimulus=0,1.5 rest=-0.5,0"
WM="imagined=4,6 stimulus=0,2 action=2,4 overt=6,8 rest=-0.5,0"
C=G:/ci_data/chisco_deriv
WC="imagined=5,8.3 stimulus=0,5 rest=-1,0"
python code/karaone_controls.py $K
for ft in evoked bandpower; do
  python code/audit.py derivatives/epochs --name meg --features $ft --win $WM --jobs 7
  python code/audit.py derivatives/nieto --name nieto --features $ft --win $WN --jobs 10
  python code/audit.py derivatives/nieto_eog --name nieto_eog --features $ft --win $WN --jobs 10
  python code/audit.py derivatives/nieto_eogfree --name nieto_eogfree --features $ft --win $WN --jobs 10
  python code/audit.py derivatives/feis --name feis --features $ft --win $WF --jobs 11
  python code/audit.py derivatives/feis_causal --name feis_causal --features $ft --win $WF --jobs 11
  for v in karaone karaone_causal karaone_eog karaone_eogfree karaone_phonemes karaone_words karaone_eogfree_phonemes karaone_eogfree_words; do
    python code/audit.py $K/$v --name $v --features $ft --win $WK --jobs 7
  done
  python code/audit.py $C/chisco --name chisco --features $ft --win $WC --jobs 2
  python code/audit.py $C/chisco_eog --name chisco_eog --features $ft --win $WC --jobs 2
done
python code/karaone_tasks.py $K/karaone --out results/karaone_tasks.csv
python code/karaone_tasks.py $K/karaone_causal --out results/karaone_tasks_causal.csv
python code/sensitivity_audit.py derivatives/feis --name feis --win 0 5 --jobs 11
python code/sensitivity_audit.py derivatives/nieto --name nieto --win 1.5 3.5 --jobs 10
python code/sensitivity_audit.py $K/karaone --name karaone --win 0 5 --jobs 7
python code/sensitivity_audit.py $C/chisco --name chisco --win 5 8.3 --jobs 2
python code/chisco_length.py G:/ci_data/chisco_raw $C/chisco --jobs 2
python code/audit_corrected.py results/audit_corrected.csv
python code/make_audit_figure.py paper_jne/fig_summary.pdf
python code/make_karaone_figure.py paper_jne/fig_karaone.pdf
echo AUDIT_ALL_DONE
