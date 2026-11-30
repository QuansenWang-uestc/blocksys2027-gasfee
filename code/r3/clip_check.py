"""Checks the assumption of Proposition 1 on held-out data: a threshold above F*exp(delta_h + Theta) would be needed to
make the clipped calibrator fail. Reports, per run, the number of broadcasts (any policy, any horizon) whose next-block
threshold exceeded F*exp(min_h delta_h + Theta), i.e. a conservative count. Writes results/r3/clip_check.json."""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim  # noqa: E402
ROOT = Path(__file__).resolve().parents[2]
out = {}
for tag, arr, sub in [("H1", "r3_holdout_merge_w.npz", "confirm/H1/K10_a0.1_p5"), ("H2", "r3_holdout_tail_w.npz", "confirm/H2/K10_a0.1_p5")]:
    A = sim.load(ROOT / "data" / arr, pct=5)
    S = json.loads((ROOT / "results/r3" / sub / "summary.json").read_text())
    blk = A["block"]; lR = np.log(A["R25"] + sim.EPS); lF = A["lF"]
    dmin = min(min(seg["delta"][1:]) for seg in S["segments"])
    z = np.load(ROOT / "results/r3" / sub / "immediate.npz")["block"]
    i0 = np.searchsorted(blk, z[0]); i1 = np.searchsorted(blk, z[-1]) + 12
    r = lR[i0 + 1:i1] - lF[i0:i1 - 1]
    out[tag] = {"n_blocks": int(len(r)), "min_delta": float(dmin), "max_log_ratio": float(r.max()),
                "n_exceed": int((r > dmin + 12).sum())}
(ROOT / "results/r3/clip_check.json").write_text(json.dumps(out, indent=1))
print(out)
