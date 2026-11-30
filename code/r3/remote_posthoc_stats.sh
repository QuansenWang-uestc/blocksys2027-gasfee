#!/bin/bash
# POST-HOC: statistics of the post-hoc runs (run after remote_posthoc.sh).
R=${R:-$(cd "$(dirname "$0")/../.." && pwd)}
export XDG_CACHE_HOME=$R/xdg TMPDIR=$R/tmp MPLCONFIGDIR=$R/xdg OMP_NUM_THREADS=2 PYTHONPATH=$R/pydeps NUMBA_CACHE_DIR=$R/numba_cache
cd $R; PY=${PY:-python3}
W="shapella:17031270:17038470 may2023:17161588:17382693"
for d in results/ph_dev_A/K10_a0.01_p5 results/ph_dev_A/K10_a0.02_p5 results/ph_dev_B/K10_a0.01_p5 results/ph_dev_B/K10_a0.02_p5 \
         results/ph_H1/K10_a0.01_p5 results/ph_H1/K10_a0.02_p5 results/ph_H2/K10_a0.01_p5 results/ph_H2/K10_a0.02_p5 results/ph_H2/K10_a0.05_p5; do
  a=$(echo $d | sed -E 's/.*_a([0-9.]+)_p5/\1/')
  [ -f $d/lsm.npz ] || { echo "missing $d"; continue; }
  $PY code/r3/stats_r3.py $d lsm immediate,dip,threshold 0 > /dev/null && echo "stats ok $d"
  $PY code/r3/posthoc_ops.py $d 10 $a $W > /dev/null && echo "ops ok $d"
done
for x in "results/dev2_A/K10_a0.1_p5 results/ph_dev_A/K10_a0.1_p5_ext" "results/dev2_B/K10_a0.1_p5 results/ph_dev_B/K10_a0.1_p5_ext" \
         "results/confirm/H1/K10_a0.1_p5 results/ph_H1/K10_a0.1_p5_ext" "results/confirm/H2/K10_a0.1_p5 results/ph_H2/K10_a0.1_p5_ext"; do
  set -- $x; [ -f $2/forecast.npz ] && $PY code/r3/posthoc_stats.py $1 $2 > /dev/null && echo "ext stats ok $2"
done
echo DONE > logs/ph_stats.DONE
