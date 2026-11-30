"""30-day (216,000-block) bin savings vs immediate for J1; output results/r3/confirm/H1/K10_a0.1_p5/bin_stats.json."""
import json, numpy as np
from pathlib import Path
d = Path(__file__).resolve().parents[2] / "results/r3/confirm/H1/K10_a0.1_p5"
Z = {p: np.load(d / f"{p}.npz") for p in ["immediate", "dip", "threshold", "lsm", "oracle"]}
blk = Z["immediate"]["block"]; b = (blk - blk[0]) // 216000; n = np.bincount(b)
c = {p: np.bincount(b, weights=Z[p]["base"] + Z[p]["tip"]) for p in Z}
sav = {p: (100 * (1 - c[p] / c["immediate"])).tolist() for p in Z}
out = {"n_per_bin": n.tolist(), "saving_pct": sav, "bins_lsm_gt_thr": int(sum(l > t for l, t in zip(sav["lsm"], sav["threshold"]))), "n_bins": int(len(n))}
(d / "bin_stats.json").write_text(json.dumps(out, indent=1)); print(out["bins_lsm_gt_thr"], out["n_bins"])
