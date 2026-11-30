#!/bin/bash
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=3
for spec in "19426587 19926587 3" "19426587 19926587 10" "23500000 24000000 10" "23500000 24000000 3"; do nice -n 10 ${PY:-python3} code/r3/pilot_lsm.py $spec; done
echo DONE
