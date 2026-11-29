"""Pilot on the Ethereum dev split (primary cell p=25, k=3, 1-alpha=0.9). Dev only, no test data."""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from core import *
from core import _aci_grouped, _qt_grouped, _dtaci
from sklearn.ensemble import HistGradientBoostingRegressor

p, k, alpha = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
d = load("eth")
Rp = d["reward"][:, d["pcts"].index(p)]
Y = labels(Rp, k)
X, ref, names = features(d, p)
g = regimes(d)
tr = split_mask(d, "eth", "train"); dv = split_mask(d, "eth", "dev")
t0 = time.time()
ok = tr & ~np.isnan(Y)
gbm = HistGradientBoostingRegressor(loss="quantile", quantile=1 - alpha, max_iter=300, random_state=0)
gbm.fit(X[ok], (u(Y) - ref)[ok])
f_gbm = uinv(ref + gbm.predict(X))
print("gbm fit %.1fs" % (time.time() - t0))
res = {}
def rep(name, c):
    r = evaluate(c, Y, dv, alpha, g=g)
    res[name] = r
    print(f"{name:28s} cov={r['coverage']:.4f} maxreg={r['max_regime_gap']:.4f} regs={[round(v,3) for v in r['regime_cov'].values()]} "
          f"tip={r['mean_tip']:.4f} exc={r['mean_excess']:.4f} medratio={r['median_ratio']:.2f} pin={r['pinball_log']:.4f} wfail={r['window_fail']:.3f}")
# raw baselines
rep("geth_style", geth_style(d))
rep("last_block", Rp.copy())
rep("ema10", ema_tip(d, p, 10))
const = np.nanquantile(Y[tr], 1 - alpha, method="higher"); rep("const_train", np.full(len(Y), const))
for W in [300, 1000, 3000, 10000]:
    rep(f"rollq_W{W}", rolling_label_quantile(Y, k, 1 - alpha, W))
rep("gbm_raw", f_gbm)
print("regime shares dev", {r: float((g[dv] == r).mean()) for r in range(3)})
# online wrappers on gbm
s = u(Y) - u(f_gbm)
idx0 = np.where(dv)[0][0]
sl = slice(idx0 - 20000, None)        # start 20k blocks before dev (warm-up inside train)
s_sl = s[sl]; g_sl = g[sl]
def wrap(q_sl):
    q = np.full(len(Y), np.nan); q[sl] = q_sl
    return uinv(u(f_gbm) + q)
g6 = groups6(d, p); g6_sl = g6[sl]
init = s[idx0 - 20000 - 5000: idx0 - 20000]; ginit = g[idx0 - 20000 - 5000: idx0 - 20000]
for gam in [0.002, 0.005, 0.01, 0.02]:
    for W in [1000, 3000]:
        q = _aci_grouped(s_sl, np.zeros(len(s_sl), np.int64), 1, alpha, gam, k, W, init, np.zeros(len(init), np.int64))
        rep(f"aci_g{gam}_W{W}", wrap(q))
        q = _aci_grouped(s_sl, g6_sl, 6, alpha, gam, k, W, init, g6[idx0 - 20000 - 5000: idx0 - 20000])
        rep(f"RC6-aci_g{gam}_W{W}", wrap(q))
okm = ~np.isnan(s_sl)
g6 = groups6(d, p); g6_sl = g6[sl]
sp = spike(d, p)
def rep2(name, c):
    rep(name, c)
    m = dv & ~np.isnan(Y); cov = c >= Y - 1e-12
    sc = [round(float(cov[m & (sp == v)].mean()), 3) for v in [0, 1]]
    g6c = [round(float(cov[m & (g6 == v)].mean()), 3) for v in range(6)]
    res[name]["spike_cov"] = sc; res[name]["g6_cov"] = g6c
    print("      spike", sc, "g6", g6c)
for eta in [0.005, 0.01, 0.02, 0.05]:
    q = _qt_grouped(np.nan_to_num(s_sl), okm, np.zeros(len(s_sl), np.int64), 1, alpha, eta, k, 0.0)
    rep2(f"qt_eta{eta}", wrap(q))
    q = _qt_grouped(np.nan_to_num(s_sl), okm, g_sl, 3, alpha, eta, k, 0.0)
    rep2(f"RC3-qt_eta{eta}", wrap(q))
    q = _qt_grouped(np.nan_to_num(s_sl), okm, g6_sl, 6, alpha, eta, k, 0.0)
    rep2(f"RC6-qt_eta{eta}", wrap(q))
sig, et = dtaci_params(alpha)
for W in [1000, 3000]:
    q = _dtaci(s_sl, alpha, GAMMAS, k, W, init, sig, et, 0)
    rep(f"dtaci_W{W}", wrap(q))
out = ROOT / "results" / "pilot" ; out.mkdir(parents=True, exist_ok=True)
(out / f"pilot_v1_dev_p{p}_k{k}_a{alpha}.json").write_text(json.dumps(res, indent=1))
