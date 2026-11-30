#!/bin/bash
cd "$(dirname "$0")/../.."
for spec in "19426587 20426587 3 cur 1" "19426587 20426587 3 cur 6" "19426587 20426587 3 med5 6" "19426587 20426587 3 cur 3"; do
  OMP_NUM_THREADS=1 nice -n 10 ${PY:-python3} code/r3/pilot_dp.py $spec
done
echo DONE
