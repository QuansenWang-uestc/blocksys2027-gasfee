#!/bin/bash
# Flashbots Mempool Dumpster (CC-0) daily CSV; generic UA; for proxy validation only.
cd "$(dirname "$0")/../../data/mempool_dumpster" 2>/dev/null || { mkdir -p "$(dirname "$0")/../../data/mempool_dumpster"; cd "$(dirname "$0")/../../data/mempool_dumpster"; }
for day in 2024-06-12 2025-03-12 2025-10-15 2023-11-15; do
  m=${day:0:7}
  [ -s $day.csv.zip ] || curl -sS -A "Mozilla/5.0 (compatible; research-data-fetch)" -o $day.csv.zip.part https://mempool-dumpster.flashbots.net/ethereum/mainnet/$m/$day.csv.zip && mv -f $day.csv.zip.part $day.csv.zip 2>/dev/null
  curl -sS -A "Mozilla/5.0 (compatible; research-data-fetch)" -o ${day}_summary.txt https://mempool-dumpster.flashbots.net/ethereum/mainnet/$m/${day}_summary.txt
  echo "$day $(date -u +%FT%TZ) $(sha256sum $day.csv.zip | cut -c1-16)"
done
echo DONE
