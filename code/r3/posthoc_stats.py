"""POST-HOC: paired day-block bootstrap of Ebb (lsm.npz in <lsm_dir>) against every policy in <ext_dir>
(same decisions; checked). Same procedure as stats_r3.py: 7,200-block days, 2,000 resamples, seed 0, saving = 1 - sum(Ebb)/sum(Y).
Holm correction over the compared baselines. Output: <ext_dir>/posthoc_stats.json"""
import sys, json, numpy as np
from pathlib import Path
lsm_dir, ext_dir = Path(sys.argv[1]), Path(sys.argv[2])
x = np.load(lsm_dir / "lsm.npz"); blk = x["block"]; cx = (x["base"] + x["tip"]).astype(float)
day = (blk - blk[0]) // 7200; nd = int(day.max()) + 1; sx = np.bincount(day, weights=cx, minlength=nd)
rng = np.random.default_rng(0); idx = rng.integers(0, nd, size=(2000, nd))
out = {"lsm_dir": str(lsm_dir), "ext_dir": str(ext_dir), "n": int(len(blk)), "n_days": nd, "vs": {}}
for f in sorted(ext_dir.glob("*.npz")):
    if f.stem in ("lsm", "immediate"):
        continue
    y = np.load(f); assert np.array_equal(y["block"], blk)
    cy = (y["base"] + y["tip"]).astype(float); sy = np.bincount(day, weights=cy, minlength=nd)
    bs = 1 - sx[idx].sum(1) / sy[idx].sum(1)
    p = max(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())), 1.0 / len(bs))   # as in stats_r3.py
    out["vs"][f.stem] = {"saving_pct": 100 * (1 - sx.sum() / sy.sum()), "ci95_pct": [100 * float(np.quantile(bs, 0.025)), 100 * float(np.quantile(bs, 0.975))],
                         "p_boot": float(p), "day_win_share": float((sx < sy).mean()), "miss": float(y["miss"].mean()),
                         "cost": float(cy.mean())}
ks = sorted(out["vs"], key=lambda k: out["vs"][k]["p_boot"]); m = len(ks); run = 0.0
for i, k in enumerate(ks):
    run = max(run, min(1.0, (m - i) * out["vs"][k]["p_boot"])); out["vs"][k]["p_holm"] = run
out["lsm_cost"] = float(cx.mean()); out["lsm_miss"] = float(x["miss"].mean())
(ext_dir / "posthoc_stats.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
