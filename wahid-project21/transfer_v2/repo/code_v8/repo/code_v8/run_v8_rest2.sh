cd ../../code
export JOBLIB_TEMP_FOLDER=E:/tmp/joblib_v8_rest
mkdir -p $JOBLIB_TEMP_FOLDER
M=E:/tmp/kout/math/repo/derivatives/epochs; K=E:/ci_data/karaone_deriv/karaone; F=E:/ci_data/feis_deriv/feis; R=../results/forward/v8_rest
r(){ echo "== $1 $(date +%H:%M)"; python -W ignore v8.py $2 $R $1 --window=$3 --rest=$4 --jobs 7; }
r meg_action $M 2:4 separate
r meg_silent $M 4:6 separate
r karaone_prompt $K -2:0 -7:-2
r karaone_imagined $K 0:2 -7:-2
r feis_stimulus $F -6:-4 10:15
r feis_overt $F 5:7 10:15
r feis_imagined $F 0:2 10:15
echo "V8_REST_DONE $(date +%H:%M)"
