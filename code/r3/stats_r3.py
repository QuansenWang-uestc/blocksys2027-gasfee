"""Round 3 statistics: paired day-block bootstrap of the relative cost saving of policy X vs baselines.
saving = 1 - sum(cost_X)/sum(cost_Y) over the same decisions; days = 7200-block groups; 2000 resamples; Holm across baselines.
Usage: stats_r3.py <dir with policy npz> <method> <baseline1,baseline2,...> [--seed 0]"""
import sys, json, numpy as np
from pathlib import Path
d = Path(sys.argv[1]); X = sys.argv[2]; Ys = sys.argv[3].split(","); seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
def load(p):
    z = np.load(d / f"{p}.npz"); return z["block"], z["tip"] + z["base"], z["miss"], z["base"], z["tip"]
bx, cx, mx, basex, tipx = load(X)
day = (bx - bx[0]) // 7200; nd = int(day.max()) + 1
rng = np.random.default_rng(seed); B = 2000
res = {"method": X, "n_decisions": int(len(bx)), "n_days": nd, "first_block": int(bx[0]), "last_block": int(bx[-1]),
       "miss": float(mx.mean()), "cost_mean": float(cx.mean()), "comparisons": {}}
pv = {}
sx = np.bincount(day, weights=cx, minlength=nd)
draws = rng.integers(0, nd, size=(B, nd))
for Y in Ys:
    by, cy, my, basey, tipy = load(Y); assert (by == bx).all()
    sy = np.bincount(day, weights=cy, minlength=nd)
    est = 1 - sx.sum() / sy.sum()
    bs = 1 - sx[draws].sum(1) / sy[draws].sum(1)
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    p = max(p, 1.0 / B)
    daywin = float((sx < sy).mean())
    res["comparisons"][Y] = {"saving_pct": 100 * est, "ci95_pct": [100 * float(np.quantile(bs, 0.025)), 100 * float(np.quantile(bs, 0.975))],
                             "p_boot": p, "day_win_share": daywin, "baseline_cost_mean": float(cy.mean()), "baseline_miss": float(my.mean()),
                             "base_saving_pct": 100 * (1 - basex.sum() / basey.sum()), "tip_change_pct": 100 * (tipx.sum() / tipy.sum() - 1)}
    pv[Y] = p
# Holm
order = sorted(pv, key=pv.get); m = len(order); run = 0
for i, Y in enumerate(order):
    run = max(run, min(1.0, (m - i) * pv[Y])); res["comparisons"][Y]["p_holm"] = run
out = d / f"stats_{X}.json"; out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
