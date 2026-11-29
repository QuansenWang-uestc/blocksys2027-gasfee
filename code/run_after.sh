#!/usr/bin/env bash
# wait for the full eth dataset, then run the eth queue (3 procs), then the rest of the base queue
cd "$(dirname "$0")/.."
while pgrep -f "build_dataset.py eth" >/dev/null; do sleep 5; done
LB=$(python3 -c "import json; print(json.load(open('data/eth_fees_meta.json'))['last_block'])")
if [ "$LB" -lt 26000000 ]; then echo "eth dataset incomplete (last block $LB); abort"; exit 1; fi
echo "$(date) start eth queue (last block $LB)"
bash code/run_queue.sh eth 3
echo "$(date) eth queue done; resume base"
bash code/run_queue.sh base 3
echo "$(date) all done"
