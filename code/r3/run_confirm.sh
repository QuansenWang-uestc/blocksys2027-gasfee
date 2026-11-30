#!/bin/bash
# Round-3 confirmatory runs J1-J5 (experiments/preregistration_r3.md). Ran on a remote CPU server. Refuses to run twice.
# Usage: run_confirm.sh <root> [MOCK]   (MOCK: arrays/outputs named MOCK_*, under a scratch root; used only for the dry run)
set -u
ROOT=$1; MODE=${2:-REAL}
cd $ROOT
export OMP_NUM_THREADS=3 PYTHONPATH=$ROOT/pydeps NUMBA_CACHE_DIR=$ROOT/numba_cache
PY=${PY:-python3}
if [ "$MODE" = REAL ]; then
  PRE=f6c63d326df95d4aae4e47f2bc377865075de6262ed3d369ac8f0857be108817
  echo "$PRE  experiments/preregistration_r3.md" > /dev/null
  sha256sum -c code/r3/CODE_SHA256SUMS || { echo "code hash mismatch"; exit 1; }
  [ -e results/confirm/CONFIRM.DONE ] && { echo "already run"; exit 1; }
  H1=data/r3_holdout_merge_w.npz; H2=data/r3_holdout_tail_w.npz; OUT=results/confirm
else
  H1=data/MOCK_holdout_merge_w.npz; H2=data/MOCK_holdout_tail_w.npz; OUT=MOCK_confirm
fi
mkdir -p $OUT logs
HI1=${HI1:-18799800}; HI2=${HI2:-26517800}
run(){ tag=$1; shift; timeout 14400 nice -n 10 $PY code/r3/run_eval.py "$@" --pct 5 --stride 5 > logs/${MODE}_confirm_$tag.log 2>&1; echo "$tag exit $?" >> logs/${MODE}_confirm_status.log; }
run J1 $H1 16320000 $HI1 10 0.1 $OUT/H1 &
run J2 $H1 16320000 $HI1 3 0.1 $OUT/H1 &
run J3 $H1 16320000 $HI1 10 0.05 $OUT/H1 &
run J4 $H2 26445184 $HI2 10 0.1 $OUT/H2 &
run J5 $H2 26445184 $HI2 3 0.1 $OUT/H2 &
wait
for d in $OUT/H1/K10_a0.1_p5 $OUT/H1/K3_a0.1_p5 $OUT/H1/K10_a0.05_p5 $OUT/H2/K10_a0.1_p5 $OUT/H2/K3_a0.1_p5; do
  $PY code/r3/stats_r3.py $d lsm immediate,dip,threshold 0 > /dev/null 2>> logs/${MODE}_confirm_status.log && echo "stats ok $d" >> logs/${MODE}_confirm_status.log
done
date > $OUT/CONFIRM.DONE
