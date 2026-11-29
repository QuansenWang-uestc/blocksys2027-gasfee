"""Day-block bootstrap for the primary cell (test split): paired differences between the proposed RC6-QT and
each online/target-aware baseline.  Days (UTC, Ethereum) or hours (Base, short window) are resampled with
replacement (1000 resamples, seed 0).  Two-sided bootstrap p-values, Holm correction per statistic.
Output: results/<chain>/stats_primary.json"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import core

chain = sys.argv[1]
core.set_chain(chain)
a = np.load(core.ROOT / "results" / chain / "arrays_p25_k3_a0.1.npz")
alpha = 0.1; lvl = 0.9
m = a["test"] & ~np.isnan(a["Y"])
Y = a["Y"][m]; ts = a["ts"][m]; g6 = a["g6"][m]
unit = 86400 if chain == "eth" else 3600
blk = ((ts - ts.min()) // unit).astype(np.int64)
nb = blk.max() + 1
spike = (g6 % 2)
others = ["qt", "aci", "dtaci_s0", "rc3_qt", "rollq", "split_conf"]
meth = ["rc6_qt"] + others


def agg(name):
    c = a[name][m].astype(np.float64)
    cov = a["cov_" + name][m].astype(np.float64)       # coverage computed in float64 by run_all.py
    out = {"cov_sum": np.bincount(blk, cov, nb), "n": np.bincount(blk, None, nb).astype(float),
           "tip_sum": np.bincount(blk, c, nb)}
    for gg in range(6):
        sel = g6 == gg
        out[f"g{gg}_cov"] = np.bincount(blk[sel], cov[sel], nb); out[f"g{gg}_n"] = np.bincount(blk[sel], None, nb).astype(float)
    sel = spike == 1
    out["sp_cov"] = np.bincount(blk[sel], cov[sel], nb); out["sp_n"] = np.bincount(blk[sel], None, nb).astype(float)
    return out


A = {nm: agg(nm) for nm in meth}


def stats(o, w):
    n = (o["n"] * w).sum()
    cov = (o["cov_sum"] * w).sum() / n
    tip = (o["tip_sum"] * w).sum() / n
    sp = (o["sp_cov"] * w).sum() / (o["sp_n"] * w).sum()
    g = [(o[f"g{i}_cov"] * w).sum() / max((o[f"g{i}_n"] * w).sum(), 1) for i in range(6)]
    return {"cov_gap": abs(cov - lvl), "spike_gap": abs(sp - lvl), "max_g6_gap": max(abs(x - lvl) for x in g), "mean_tip": tip}


rng = np.random.default_rng(0)
W = np.stack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(1000)]).astype(float)
ones = np.ones(nb)
res = {"unit_seconds": unit, "n_blocks_resampled": int(nb), "B": 1000, "comparisons": {}}
point = {nm: stats(A[nm], ones) for nm in meth}
boot = {nm: [stats(A[nm], w) for w in W] for nm in meth}
for st in ["cov_gap", "spike_gap", "max_g6_gap", "mean_tip"]:
    pv = {}
    for o in others:
        if st == "mean_tip":
            dlt = np.array([b1[st] / b2[st] - 1 for b1, b2 in zip(boot["rc6_qt"], boot[o])]) * 100
            pt = (point["rc6_qt"][st] / point[o][st] - 1) * 100
        else:
            dlt = np.array([b1[st] - b2[st] for b1, b2 in zip(boot["rc6_qt"], boot[o])]) * 100
            pt = (point["rc6_qt"][st] - point[o][st]) * 100
        p = min(1.0, 2 * min((dlt <= 0).mean(), (dlt >= 0).mean()))
        res["comparisons"].setdefault(st, {})[o] = {"delta": pt, "ci_lo": float(np.quantile(dlt, 0.025)),
                                                   "ci_hi": float(np.quantile(dlt, 0.975)), "p": float(p)}
        pv[o] = p
    # Holm
    order = sorted(pv, key=lambda x: pv[x]); mlt = len(order); run = 0
    for i, o in enumerate(order):
        run = max(run, min(1.0, (mlt - i) * pv[o]))
        res["comparisons"][st][o]["p_holm"] = run
res["point"] = point
(core.ROOT / "results" / chain / "stats_primary.json").write_text(json.dumps(res, indent=1))
for st, v in res["comparisons"].items():
    print(st, {o: (round(x["delta"], 3), round(x["ci_lo"], 3), round(x["ci_hi"], 3), round(x["p_holm"], 4)) for o, x in v.items()})
