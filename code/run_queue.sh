#!/usr/bin/env bash
# Usage: run_queue.sh <chain> [procs]   -- runs all 18 cells of a chain, one process per cell, <= procs in parallel
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
CH=$1; P=${2:-3}
CELLS=""
for p in 25 50; do for k in 1 3 10; do for a in 0.2 0.1 0.05; do CELLS="$CELLS $p:$k:$a"; done; done; done
# primary cell first (it is the slowest)
CELLS="25:3:0.1 $(echo $CELLS | tr ' ' '\n' | grep -v '^25:3:0.1$' | tr '\n' ' ')"
echo $CELLS | tr ' ' '\n' | grep -v '^$' | xargs -P "$P" -I{} sh -c "nice -n 10 $PY code/run_all.py $CH --cells {} >> logs/run_${CH}_cells.log 2>&1"
echo "queue $CH done"
