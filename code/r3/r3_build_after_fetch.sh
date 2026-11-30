#!/bin/bash
cd "$(dirname "$0")/../.."
PY=${PY:-python3}
count_missing(){ python3 -c "
import os
need=[b+1023 for b in range(15537394,18799999-1022,1024)]+[b+1023 for b in range(26445184,26518000-1022,1024)]
have=set(int(f[3:-8]) for f in os.listdir('data/holdout_raw/eth') if f.endswith('.json.gz'))
print(len(set(need)-have))"; }
until [ "$(count_missing)" = "0" ]; do sleep 20; done
sleep 30; pkill -f "code/fetch_holdout.py eth 15537394" ; rm -f data/holdout_raw/eth/*.tmp
echo "fetch complete $(date)"
nice -n 10 $PY code/r3/build_holdout.py 15537394 18799999 data/r3_holdout_merge_w.npz || exit 1
nice -n 10 $PY code/r3/build_holdout.py 26445184 26518000 data/r3_tail_only_w.npz || exit 1
nice -n 10 $PY code/r3/assemble_holdout.py || exit 1
echo BUILD_DONE
