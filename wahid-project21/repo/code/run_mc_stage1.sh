#!/bin/sh
# Stage 1 (preregistration Section 10): both sizes in parallel, every participant in parallel.
OPT="--arch megconformer --lr 1e-4 --wd 5e-2 --window picture --no-artic --seeds 0 1 2"
sh code/run_parallel.sh derivatives/epochs results/mc_size_small_picture.csv $OPT --mc-layers 2 --mc-dim 64 --mc-heads 4 &
sh code/run_parallel.sh derivatives/epochs results/mc_size_base_picture.csv $OPT --mc-layers 4 --mc-dim 144 --mc-heads 4 &
wait
echo STAGE1_DONE
