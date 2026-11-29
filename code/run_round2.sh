#!/usr/bin/env bash
# Round 2 (2026-11-24): resumable runner for the analyses that were missing after the 2026-11-19 interruption.
# Each step runs only if its DONE marker is missing.  Frozen configuration: no change to run_all.py/core.py.
cd "$(dirname "$0")/.."
PY=${PY:-python3}
export PYTHONPATH=code/.pydeps
step() {  # step <name> <done-marker> <cmd...>
  local name=$1 mk=$2; shift 2
  if [ -f "$mk" ]; then echo "$(date '+%F %T') skip $name (done)"; return 0; fi
  echo "$(date '+%F %T') start $name"
  if nice -n 10 "$@"; then date '+%F %T' > "$mk"; echo "$(date '+%F %T') done $name"; else echo "$(date '+%F %T') FAILED $name"; return 1; fi
}
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMBA_NUM_THREADS=6
step stats_eth results/eth/stats_primary.DONE $PY code/stats.py eth
[ -f results/base/stats_primary.json ] && [ ! -f results/base/stats_primary.DONE ] && date '+%F %T (marker added round 2; file from 2026-11-19 16:40)' > results/base/stats_primary.DONE
# timing: single thread, as documented in timing.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 step timing results/timing.DONE $PY code/timing.py
# ablation/sensitivity/reproduction on the primary cell (code/sensitivity.py), 6 threads
for ch in base eth; do step sens_$ch results/$ch/sens_primary.DONE $PY code/sensitivity.py $ch; done
echo "$(date '+%F %T') ALL DONE"
