"""Round 3: assemble the never-used held-out feeHistory chunks into exact-wei arrays (same format as r3_eth_w.npz).
Prints only counts and checksums (no fee values), so the held-out data stay unseen until the confirmation run.
Usage: build_holdout.py <first_block> <last_block> <out.npz>"""
import gzip, json, sys, hashlib
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
first, last, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
raw = ROOT / "data" / "holdout_raw" / "eth"
P = [0, 1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 95, 99]
cols = {p: P.index(p) for p in [1, 2, 5, 10, 25, 50, 75]}
b = first; blocks, bf, gu, R = [], [], [], {p: [] for p in cols}
while b + 1023 <= last:
    f = raw / f"fh_{b + 1023}.json.gz"
    if not f.exists():
        sys.exit(f"GAP at chunk ending {b + 1023}")
    r = json.load(gzip.open(f, "rt"))["result"]
    assert int(r["oldestBlock"], 16) == b and len(r["reward"]) == 1024
    blocks.append(np.arange(b, b + 1024)); bf.append([int(x, 16) / 1e9 for x in r["baseFeePerGas"][:-1]]); gu.append(r["gasUsedRatio"])
    for p, c in cols.items():
        R[p].append([int(row[c], 16) for row in r["reward"]])
    b += 1024
arr = {"block": np.concatenate(blocks), "base_fee": np.concatenate(bf).astype(np.float64),
       "gas_used": np.concatenate(gu).astype(np.float32)}
for p in cols:
    arr[f"R{p}w"] = np.concatenate(R[p]).astype(np.int64)
np.savez(out, **arr)
h = hashlib.sha256(out.read_bytes()).hexdigest()
print(json.dumps({"out": str(out.name), "first": int(arr["block"][0]), "last": int(arr["block"][-1]), "n": int(len(arr["block"])), "sha256": h}))
