#!/usr/bin/env bash
# KaraOne audit pipeline: extract the needed files, prepare zero-phase and causal epochs, and run
# every analysis of the audit. Paths: raw archives in G:/ci_data/karaone_raw, epochs in
# G:/ci_data/karaone_deriv (outside the repository; derivatives are re-created by this script).
#   bash code/run_karaone.sh
set -e
RAW=G:/ci_data/karaone_raw
SRC=G:/ci_data/karaone
DER=G:/ci_data/karaone_deriv
WIN="imagined=0,5 stimulus=-2,0 overt=5.05,7.05 rest=-7,-2"

cd "$SRC"
for f in "$RAW"/*.tar.bz2; do
  s=$(basename "$f" .tar.bz2)
  (tar --force-local -xjf "../karaone_raw/$s.tar.bz2" --wildcards "*/epoch_inds.mat" "*.cnt" "*kinect_data/labels.txt" \
     && echo "extracted $s") &
done
wait
cd - > /dev/null

python code/prepare_karaone.py "$SRC" "$DER/karaone"
python code/prepare_karaone.py "$SRC" "$DER/karaone_causal" --causal

for ft in evoked bandpower; do
  python code/audit.py "$DER/karaone" --name karaone --features $ft --win $WIN --jobs 7
  python code/audit.py "$DER/karaone_eog" --name karaone_eog --features $ft --win $WIN --jobs 7
done
python code/audit.py "$DER/karaone_causal" --name karaone_causal --features bandpower --win $WIN --jobs 7
python code/upgrade_nested.py "$DER/karaone" --onset 0.0 --tag karaone_imagined --out results/upgrade_nested_karaone_imagined.csv --jobs 5
python code/upgrade_nested.py "$DER/karaone" --onset 5.05 --tag karaone_overt --out results/upgrade_nested_karaone_overt.csv --jobs 5
python code/segment_deep.py "$DER/karaone" --name karaone --win 0 5 --seeds 0
echo KARAONE_DONE
