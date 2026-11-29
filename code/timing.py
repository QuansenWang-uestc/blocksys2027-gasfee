"""Per-decision compute cost of the wrappers (single thread, numba-compiled, after warm-up) on the Ethereum
primary cell.  Output: results/timing.json"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import core
from core import _qt_grouped, _aci_grouped, _dtaci, GAMMAS, dtaci_params
from sklearn.ensemble import HistGradientBoostingRegressor
core.set_chain("eth")
d = core.load("eth")
p, k, alpha = 25, 3, 0.1
Rp = d["reward"][:, d["pcts"].index(p)]; Y = core.labels(Rp, k)
X, ref, names = core.features(d, p)
n = 1_000_000
sl = slice(len(Y) - n - 20, len(Y) - 20)
tr = core.split_mask(d, "eth", "train") & ~np.isnan(Y)
gbm = HistGradientBoostingRegressor(loss="quantile", quantile=0.9, max_iter=300, random_state=0).fit(X[tr], (core.u(Y) - ref)[tr])
t0 = time.perf_counter(); f = core.uinv(ref[sl] + gbm.predict(X[sl])); t_gbm = time.perf_counter() - t0
logf = core.u(f); Yw = np.rint(Y[sl] * 1e9); ok = np.ones(n, bool); g6 = core.groups6(d, p)[sl]
s = core.score(Y[sl], f)
res = {}
for rep in range(2):   # first pass compiles
    t0 = time.perf_counter(); _qt_grouped(logf, Yw, ok, g6, 6, alpha, 0.005, k, 0.0, core.EPS); t1 = time.perf_counter()
    _aci_grouped(s, logf, Yw, np.zeros(n, np.int64), 1, alpha, 0.005, k, 1000, s[:1000], np.zeros(1000, np.int64), core.EPS); t2 = time.perf_counter()
    sig, et = dtaci_params(alpha)
    _dtaci(s, logf, Yw, alpha, GAMMAS, k, 1000, s[:1000], sig, et, 0, core.EPS); t3 = time.perf_counter()
res = {"n_decisions": n, "rcqt_us_per_decision": (t1 - t0) / n * 1e6, "aci_us_per_decision": (t2 - t1) / n * 1e6,
       "dtaci_us_per_decision": (t3 - t2) / n * 1e6, "gbm_us_per_decision": t_gbm / n * 1e6,
       "note": "single process, OMP_NUM_THREADS=1, includes tip rounding; GBM = batch predict"}
(core.ROOT / "results" / "timing.json").write_text(json.dumps(res, indent=1))
print(res)
