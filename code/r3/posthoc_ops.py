"""POST-HOC: operating-point and short-run analyses of a run directory (per-decision npz files).
For each policy:
  - cost and miss; savings vs immediate and threshold under a miss penalty: a missed transaction pays its charged cost
    (base fee after the deadline + tip) times (1 + pi), pi in {0, 0.5, 1, 4};
  - miss rate on the top-decile days by mean base fee and by base-fee volatility (std of log changes), 7,200-block days;
  - distribution of daily miss rates (max, 99th and 95th percentile, share of days above 2 alpha);
  - per-horizon miss (h = K - jstar + 1, horizons with >= 1% of decisions) and the worst horizon;
  - optional named block windows (Shapella day, May 2023).
Usage: posthoc_ops.py <rundir> <K> <alpha> [name:lo:hi ...]. Output: <rundir>/posthoc_ops.json"""
import sys, json, numpy as np
from pathlib import Path
d = Path(sys.argv[1]); K = int(sys.argv[2]); alpha = float(sys.argv[3])
wins = [(w.split(":")[0], int(w.split(":")[1]), int(w.split(":")[2])) for w in sys.argv[4:]]
pols = [p.stem for p in sorted(d.glob("*.npz"))]
Z = {p: np.load(d / f"{p}.npz") for p in pols}
imm = Z["immediate"]; blk = imm["block"]; day = (blk - blk[0]) // 7200; nd = int(day.max()) + 1
full = np.bincount(day, minlength=nd) >= 3600                       # ignore a short trailing day
lb = np.log(imm["base"].astype(float))                               # base fee paid by immediate (proxy for the level)
lvl = np.bincount(day, weights=imm["base"], minlength=nd) / np.maximum(np.bincount(day, minlength=nd), 1)
dl = np.diff(lb, prepend=lb[0]); vol = np.sqrt(np.bincount(day, weights=dl ** 2, minlength=nd) / np.maximum(np.bincount(day, minlength=nd), 1))
topL = full & (lvl >= np.quantile(lvl[full], 0.9)); topV = full & (vol >= np.quantile(vol[full], 0.9))
out = {"rundir": str(d), "K": K, "alpha": alpha, "n": int(len(blk)), "n_days": int(full.sum()), "policies": {}}
cost0 = {p: (Z[p]["base"] + Z[p]["tip"]).astype(float) for p in pols}
for p in pols:
    z = Z[p]; m = z["miss"].astype(float); r = {"miss": float(m.mean()), "cost": float(cost0[p].mean())}
    dm = np.bincount(day, weights=m, minlength=nd)[full] / np.bincount(day, minlength=nd)[full]
    r["miss_topdecile_level"] = float(m[topL[day]].mean()); r["miss_topdecile_vol"] = float(m[topV[day]].mean())
    r["daily_miss_max"] = float(dm.max()); r["daily_miss_p99"] = float(np.quantile(dm, 0.99)); r["daily_miss_p95"] = float(np.quantile(dm, 0.95))
    r["share_days_above_2alpha"] = float((dm > 2 * alpha).mean())
    h = K - z["jstar"].astype(int) + 1; ph = {}
    for g in range(1, K + 1):
        s = h == g
        if s.mean() >= 0.01:
            ph[g] = [float(s.mean()), float(m[s].mean())]
    r["per_horizon"] = ph; r["worst_horizon_miss"] = max(v[1] for v in ph.values())
    for nm, lo, hi in wins:
        s = (blk >= lo) & (blk < hi)
        if s.any():
            r[f"miss_{nm}"] = float(m[s].mean())
    for pi in [0.0, 0.5, 1.0, 4.0]:
        r[f"cost_pen{pi}"] = float((cost0[p] * (1 + pi * m)).mean())
    out["policies"][p] = r
for pi in [0.0, 0.5, 1.0, 4.0]:
    for p in pols:
        for Y in ["immediate", "threshold"]:
            if Y in pols:
                out["policies"][p][f"sav_vs_{Y}_pen{pi}"] = 100 * (1 - out["policies"][p][f"cost_pen{pi}"] / out["policies"][Y][f"cost_pen{pi}"])
(d / "posthoc_ops.json").write_text(json.dumps(out, indent=1))
print(json.dumps({p: {k: v for k, v in r.items() if k != "per_horizon"} for p, r in out["policies"].items()}, indent=0)[:3000])
