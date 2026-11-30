#!/bin/bash
# POST-HOC runs on the remote CPU server. Wave 1: development data; wave 2: held-out data (post hoc).
R=${R:-$(cd "$(dirname "$0")/../.." && pwd)}
export PIP_CACHE_DIR=$R/pipcache XDG_CACHE_HOME=$R/xdg TMPDIR=$R/tmp MPLCONFIGDIR=$R/xdg
export OMP_NUM_THREADS=2 PYTHONPATH=$R/pydeps NUMBA_CACHE_DIR=$R/numba_cache
cd $R
PY=${PY:-python3}
E="--pct 5 --stride 5"
# wave 1: development windows A (2024) and B (2025)
for a in 0.01 0.02; do
  nice -n 10 $PY code/r3/run_eval.py data/r3_eth_w.npz 19600000 20600000 10 $a results/ph_dev_A $E > logs/ph_devA_a$a.log 2>&1 &
  nice -n 10 $PY code/r3/run_eval.py data/r3_eth_w.npz 23000000 24000000 10 $a results/ph_dev_B $E > logs/ph_devB_a$a.log 2>&1 &
done
nice -n 10 $PY code/r3/run_eval_ext.py data/r3_eth_w.npz 19600000 20600000 10 0.1 results/ph_dev_A $E > logs/ph_devA_ext.log 2>&1 &
nice -n 10 $PY code/r3/run_eval_ext.py data/r3_eth_w.npz 23000000 24000000 10 0.1 results/ph_dev_B $E > logs/ph_devB_ext.log 2>&1 &
wait
echo DONE > logs/ph_wave1.DONE
# wave 2: held-out data, POST HOC (the pre-specified J1-J5 results are not changed)
for a in 0.01 0.02; do
  nice -n 10 $PY code/r3/run_eval.py data/r3_holdout_merge_w.npz 16320000 18799800 10 $a results/ph_H1 $E > logs/ph_H1_a$a.log 2>&1 &
done
for a in 0.01 0.02 0.05; do
  nice -n 10 $PY code/r3/run_eval.py data/r3_holdout_tail_w.npz 26445184 26517800 10 $a results/ph_H2 $E > logs/ph_H2_a$a.log 2>&1 &
done
nice -n 10 $PY code/r3/run_eval_ext.py data/r3_holdout_merge_w.npz 16320000 18799800 10 0.1 results/ph_H1 $E > logs/ph_H1_ext.log 2>&1 &
nice -n 10 $PY code/r3/run_eval_ext.py data/r3_holdout_tail_w.npz 26445184 26517800 10 0.1 results/ph_H2 $E > logs/ph_H2_ext.log 2>&1 &
wait
echo DONE > logs/ph_wave2.DONE
