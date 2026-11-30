"""Round 3: exact per-block arrays for the online evaluator. p25/p50 tips as integer wei (int64), base fee gwei (float64)."""
import numpy as np, sys
src, dst = sys.argv[1], sys.argv[2]
d = np.load(src); P = list(d["pcts"])
out = {"block": d["block"], "base_fee": d["base_fee"], "gas_used": d["gas_used"].astype(np.float32)}
for p in [1, 2, 5, 10, 25, 50, 75]:
    out[f"R{p}w"] = np.rint(d["reward"][:, P.index(p)] * 1e9).astype(np.int64)
np.savez(dst, **out); print(dst, len(out["block"]), int(out["block"][0]), int(out["block"][-1]))
