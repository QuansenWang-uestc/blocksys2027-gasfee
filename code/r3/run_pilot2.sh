#!/bin/bash
cd "$(dirname "$0")/../.."
for spec in "19426587 20426587 3 cur" "19426587 20426587 3 med5" "19426587 20426587 3 med20" "19426587 20426587 10 med5" "23500000 24500000 3 med5"; do
  OMP_NUM_THREADS=1 nice -n 10 ${PY:-python3} code/r3/pilot2.py $spec
done
echo DONE
