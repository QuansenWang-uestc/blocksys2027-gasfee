"""Round-2 analysis on the primary cell (p=25, k=3, 1-alpha=0.90) of one chain.  Frozen design, no re-selection.
(1) Reproduction check: rebuild the GBM base predictor exactly as run_all.py and re-run QT and RCQT with the
    dev-selected step sizes; the per-block inclusion indicators must equal results/<chain>/arrays_p25_k3_a0.1.npz.
(2) State ablation (2x2): none (QT, 1 state), base-fee direction only (3 states), tip spike only (2 states),
    both (RCQT, 6 states).  The spike-only variant is new; its step size is chosen by the same frozen rule
    (lowest development log-pinball over the same grid).
(3) Step-size sensitivity: test metrics of QT and RCQT for every value of the grid (selection unchanged).
Output (atomic): results/<chain>/sens_primary.json"""
import sys, json, time, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import core
from core import load, split_mask, labels, regimes, spike, groups6, features, evaluate, _qt_grouped
from sklearn.ensemble import HistGradientBoostingRegressor
from run_all import ETA_GRID, WARM, periods

chain = sys.argv[1]
core.set_chain(chain)
t0 = time.time()
d = load(chain)
p, k, alpha = 25, 3, 0.1
lvl = 1 - alpha
Rp = d["reward"][:, d["pcts"].index(p)]
Y = labels(Rp, k)
X, ref, names = features(d, p)
tr = split_mask(d, chain, "train"); dv = split_mask(d, chain, "dev"); te = split_mask(d, chain, "test")
g3 = regimes(d); sp = spike(d, p); g6 = groups6(d, p)
ts, per, day, month = periods(chain, d["block"])
ok = tr & ~np.isnan(Y)
gbm = HistGradientBoostingRegressor(loss="quantile", quantile=lvl, max_iter=300, random_state=0)
gbm.fit(X[ok], (core.u(Y) - ref)[ok])
f_gbm = core.uinv(ref + gbm.predict(X))
i0 = np.where(dv)[0][0] - WARM
sl = slice(i0, None)
Yw = np.rint(np.nan_to_num(Y, nan=-1.0) * 1e9)
okY = ~np.isnan(Y)
extra = {"regime": g3, "spike": sp, "g6": g6}
logf = core.u(f_gbm)[sl]


def run(gr, ng, eta):
    w = _qt_grouped(logf, Yw[sl], okY[sl], gr[sl].astype(np.int64), ng, alpha, eta, k, 0.0, core.EPS)
    c = np.full(len(Y), np.nan); c[sl] = w / 1e9
    return c


def short(m):
    return max(max(0.0, lvl - v) for v in m["g6_cov"].values())


def wgap(m):
    n = sum(m["g6_n"].values())
    return sum(m["g6_n"][g] / n * abs(m["g6_cov"][g] - lvl) for g in m["g6_n"])


VARIANTS = {"none": (np.zeros(len(Y), np.int64), 1), "direction": (g3, 3), "spike": (sp, 2), "both": (g6, 6)}
out = {"cell": {"chain": chain, "p": p, "k": k, "alpha": alpha}, "eta_grid": ETA_GRID, "variants": {}}
tips_sel = {}
for vn, (gr, ng) in VARIANTS.items():
    rows = {}
    for eta in ETA_GRID:
        c = run(gr, ng, eta)
        mt = evaluate(c, Y, te, alpha, quarter=per, extra=extra)
        md = evaluate(c, Y, dv, alpha)
        rows[str(eta)] = {"dev_pinball": md["pinball_log"], "test": {kk: mt[kk] for kk in
                          ["n", "coverage", "gap", "mean_tip", "median_ratio", "pinball_log", "window_fail", "max_quarter_gap",
                           "g6_cov", "g6_n", "g6_maxgap", "regime_maxgap", "spike_cov"]}}
        rows[str(eta)]["test"]["g6_short"] = short(mt); rows[str(eta)]["test"]["g6_wgap"] = wgap(mt)
        if vn in ("none", "both"):
            tips_sel[(vn, eta)] = c
    sel = min(ETA_GRID, key=lambda e: rows[str(e)]["dev_pinball"])
    out["variants"][vn] = {"selected_eta": sel, "by_eta": rows}
# reproduction check against the stored per-block arrays of the main run
a = np.load(core.ROOT / "results" / chain / "arrays_p25_k3_a0.1.npz")
m = np.zeros(len(Y), bool); m[i0:] = True
chk = {}
for vn, stored in [("none", "qt"), ("both", "rc6_qt")]:
    eta = out["variants"][vn]["selected_eta"]
    c = tips_sel[(vn, eta)][m]
    cov_new = np.rint(c * 1e9) >= Yw[m]
    chk[stored] = {"eta": eta, "cov_identical": bool(np.array_equal(cov_new, a["cov_" + stored])),
                   "max_rel_tip_diff": float(np.nanmax(np.abs(c.astype(np.float32) - a[stored]) / np.maximum(np.abs(a[stored]), 1e-12)))}
out["reproduction"] = chk
out["runtime_s"] = time.time() - t0
f = core.ROOT / "results" / chain / "sens_primary.json"
tmp = f.with_suffix(".json.tmp"); tmp.write_text(json.dumps(out, indent=1)); os.replace(tmp, f)
print(json.dumps(chk), {vn: v["selected_eta"] for vn, v in out["variants"].items()}, f"{out['runtime_s']:.0f}s")
