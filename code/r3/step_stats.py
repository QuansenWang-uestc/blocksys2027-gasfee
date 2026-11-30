"""Per-policy broadcast-step statistics for a run directory: share of decisions per step, mean tip per step, and mean ratio of
the base fee paid to the base fee paid by immediate broadcast, per step. Output <dir>/step_stats.json."""
import sys, json, numpy as np
from pathlib import Path
d = Path(sys.argv[1]); K = int(sys.argv[2])
imm = np.load(d / "immediate.npz")["base"]; out = {}
for p in ["immediate", "dip", "threshold", "lsm", "oracle"]:
    z = np.load(d / f"{p}.npz"); j = z["jstar"].astype(int); r = z["base"] / imm
    out[p] = {"share": [float((j == k).mean()) for k in range(1, K + 1)],
              "tip": [float(z["tip"][j == k].mean()) if (j == k).any() else None for k in range(1, K + 1)],
              "base_ratio": [float(r[j == k].mean()) if (j == k).any() else None for k in range(1, K + 1)],
              "tip_mean": float(z["tip"].mean())}
(d / "step_stats.json").write_text(json.dumps(out, indent=1)); print("ok")
