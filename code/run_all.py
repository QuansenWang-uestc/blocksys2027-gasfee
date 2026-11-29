"""Full experiment for one chain and a list of cells (p, k, alpha).  Design frozen in experiments/pilot_log.md.
Hyperparameters of every method are selected per cell by the lowest dev log-pinball loss; the test split
is evaluated once with the selected values.  Results: results/<chain>/cell_p{p}_k{k}_a{alpha}.json
(+ per-block arrays for the primary cell)."""
import sys, json, time, datetime, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import core
from core import (load, split_mask, labels, regimes, spike, groups6, features, geth_style, ema_tip,
                  rolling_label_quantile, evaluate, GAMMAS, dtaci_params, _qt_grouped, _aci_grouped, _dtaci, _qt_state_at)
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler

ROOT = core.ROOT
ETA_GRID = [0.005, 0.01, 0.02, 0.05]
GAMMA_GRID = [0.002, 0.005, 0.01, 0.02]
W_ROLL = [300, 1000, 3000, 10000]
W_ACI = 1000
WARM = 20000
SEEDS = [0, 1, 2, 3, 4]
ONLINE = ("qt", "rc3_qt", "rc6_qt", "aci", "rc6_aci", "dtaci")


def periods(chain, block):
    h = json.loads((ROOT / "data" / f"{chain}_headers.json").read_text())["headers"]
    hb = np.array([x[0] for x in h]); ht = np.array([x[1] for x in h])
    assert hb.min() <= block.min() + 1000 and hb.max() >= block.max() - 1000, "headers do not cover the blocks"
    ts = np.interp(block, hb, ht)
    dt = pd.to_datetime(ts, unit="s", utc=True)
    if chain == "eth":
        per = (dt.year.values * 10 + dt.quarter.values)          # e.g. 20242 = 2024Q2
    else:
        per = ((ts - ts.min()) // (6 * 3600)).astype(int)        # 6-hour bins (Base has 0.2 s blocks)
    day = ((ts - ts.min()) // 86400).astype(np.int64)
    month = dt.year.values * 100 + dt.month.values
    return ts, per.astype(np.int64), day, month.astype(np.int64)


def run_cell(chain, d, cache, p, k, alpha, primary):
    t0 = time.time()
    lvl = 1 - alpha
    Rp = d["reward"][:, d["pcts"].index(p)]
    Y = labels(Rp, k)
    if p not in cache:
        cache[p] = features(d, p)
    X, ref, names = cache[p]
    g3 = regimes(d); sp = spike(d, p); g6 = groups6(d, p)
    tr = split_mask(d, chain, "train"); dv = split_mask(d, chain, "dev"); te = split_mask(d, chain, "test")
    ts, per, day, month = cache["periods"]
    extra = {"regime": g3, "spike": sp, "g6": g6}
    out = {"cell": {"chain": chain, "p": p, "k": k, "alpha": alpha}, "methods": {}, "selected": {}, "dev": {}}
    tips = {}

    def ev(name, c, sel=None):
        c = core.to_wei_up(c) if not name.startswith(ONLINE) else c
        out["methods"][name] = evaluate(c, Y, te, alpha, quarter=per, extra=extra)
        out["dev"][name] = evaluate(c, Y, dv, alpha, extra=extra)
        if sel is not None:
            out["selected"][name] = sel
        tips[name] = c

    # ---------------- base predictors / raw baselines
    ok = tr & ~np.isnan(Y)
    gbm = HistGradientBoostingRegressor(loss="quantile", quantile=lvl, max_iter=300, random_state=0)
    gbm.fit(X[ok], (core.u(Y) - ref)[ok])
    f_gbm = core.uinv(ref + gbm.predict(X))
    if primary:   # linear QR is only needed for the main table and the pluggability study
        rng = np.random.default_rng(0)
        sub = rng.choice(np.where(ok)[0], size=min(30000, ok.sum()), replace=False)
        sc = StandardScaler().fit(X[sub])
        lqr = QuantileRegressor(quantile=lvl, alpha=0.0, solver="highs").fit(sc.transform(X[sub]), (core.u(Y) - ref)[sub])
        f_lqr = core.uinv(ref + lqr.predict(sc.transform(X)))
    f_geth = geth_style(d)
    f_last = Rp.copy()
    f_ema = ema_tip(d, p, 10)
    const = float(np.nanquantile(Y[tr | dv], lvl, method="higher"))
    ev("const", np.full(len(Y), const), {"tip": const})
    ev("geth", f_geth); ev("last", f_last); ev("ema", f_ema)
    best = None
    for W in W_ROLL:
        c = rolling_label_quantile(Y, k, lvl, W)
        pin = evaluate(c, Y, dv, alpha)["pinball_log"]
        if best is None or pin < best[0]:
            best = (pin, W, c)
    ev("rollq", best[2], {"W": best[1]})
    ev("gbm_raw", f_gbm)
    if primary:
        ev("lqr_raw", f_lqr)
    s_gbm = core.score(Y, f_gbm)
    dvs = s_gbm[dv & ~np.isnan(s_gbm)]
    n = len(dvs); r = int(np.ceil(lvl * (n + 1)))
    q_split = np.sort(dvs)[min(r, n) - 1]
    ev("split_conf", core.uinv(core.u(f_gbm) + q_split), {"q": float(q_split)})

    # ---------------- online wrappers
    i0 = np.where(dv)[0][0] - WARM
    sl = slice(i0, None)

    Yw = np.rint(np.nan_to_num(Y, nan=-1.0) * 1e9)
    okY = ~np.isnan(Y)

    def wrap(wei_sl):
        c = np.full(len(Y), np.nan); c[sl] = wei_sl / 1e9
        return c

    def tune_qt(f, gr, ng, label):
        logf = core.u(f)[sl]
        best = None
        for eta in ETA_GRID:
            w = _qt_grouped(logf, Yw[sl], okY[sl], gr[sl].astype(np.int64), ng, alpha, eta, k, 0.0, core.EPS)
            c = wrap(w)
            pin = evaluate(c, Y, dv, alpha)["pinball_log"]
            if best is None or pin < best[0]:
                best = (pin, eta, c)
        ev(label, best[2], {"eta": best[1]})
        return best

    zeros = np.zeros(len(Y), np.int64)
    b_qt = tune_qt(f_gbm, zeros, 1, "qt")
    b_rc3 = tune_qt(f_gbm, g3, 3, "rc3_qt")
    b_rc6 = tune_qt(f_gbm, g6, 6, "rc6_qt")
    s_sl = s_gbm[sl]; logf_gbm = core.u(f_gbm)[sl]
    init = s_gbm[i0 - 5000: i0]   # 5,000 training-split scores (their labels mature at most k blocks after i0; no test data)
    best = None
    for gam in GAMMA_GRID:
        w = _aci_grouped(s_sl, logf_gbm, Yw[sl], zeros[sl], 1, alpha, gam, k, W_ACI, init, zeros[:5000], core.EPS)
        c = wrap(w); pin = evaluate(c, Y, dv, alpha)["pinball_log"]
        if best is None or pin < best[0]:
            best = (pin, gam, c)
    ev("aci", best[2], {"gamma": best[1], "W": W_ACI})
    if primary:
        best = None
        for gam in GAMMA_GRID:
            w = _aci_grouped(s_sl, logf_gbm, Yw[sl], g6[sl], 6, alpha, gam, k, W_ACI, init, g6[i0 - 5000: i0], core.EPS)
            c = wrap(w); pin = evaluate(c, Y, dv, alpha)["pinball_log"]
            if best is None or pin < best[0]:
                best = (pin, gam, c)
        ev("rc6_aci", best[2], {"gamma": best[1], "W": W_ACI})
    sig, et = dtaci_params(alpha)
    for sd in (SEEDS if primary else SEEDS[:1]):   # 5 seeds for the main comparison, seed 0 elsewhere
        w = _dtaci(s_sl, logf_gbm, Yw[sl], alpha, GAMMAS, k, W_ACI, init, sig, et, sd, core.EPS)
        ev(f"dtaci_s{sd}", wrap(w), {"W": W_ACI, "sigma": sig, "eta": float(et), "seed": sd})
    # ---------------- pluggability (primary cell only)
    if primary:
        for nm, f in [("geth", f_geth), ("last", f_last), ("ema", f_ema), ("lqr", f_lqr)]:
            tune_qt(f, zeros, 1, f"qt@{nm}")
            tune_qt(f, g6, 6, f"rc6_qt@{nm}")
    # ---------------- guarantee bookkeeping for the proposed method (Proposition 1)
    s_all = s_gbm[sl][~np.isnan(s_gbm[sl])]
    B = float(np.max(s_all))                         # upper bound on scores over the whole run
    zero_share = float((Y[te & ~np.isnan(Y)] == 0).mean())
    eta = b_rc6[1]
    ng = {int(v): int(((g6 == v) & te & ~np.isnan(Y)).sum()) for v in range(6)}
    # one-sided bound of Proposition 1 on any contiguous segment (here: the test split), q in [.., B + eta(1-alpha)(k+1)]
    # and q >= -B_low - eta*alpha*(k+1) at segment start => use the realised start/end of q is not needed for the bound
    te_idx = np.where(te)[0]
    t_s = te_idx[0] - i0 + k            # feedback processed from here on belongs to decisions issued in test
    qa, qb, cnt = _qt_state_at(core.u(f_gbm)[sl], Yw[sl], okY[sl], g6[sl].astype(np.int64), 6, alpha, eta, k, 0.0, core.EPS, t_s)
    cov_te = np.rint(np.nan_to_num(tips["rc6_qt"], nan=-1) * 1e9) >= Yw
    bound = {}
    for v in range(6):
        nn = int(cnt[v])
        top = max(qa[v], B + k * eta * (1 - alpha))
        bound[v] = {"n": nn, "q_start": float(qa[v]), "q_end": float(qb[v]),
                    "lower_bound": float(1 - alpha - (top - qa[v]) / (eta * nn)) if nn > 0 else None,
                    "realised": float(cov_te[te & (g6 == v) & ~np.isnan(Y)].mean())}
    out["bound"] = {"B": B, "eta": eta, "k": k, "zero_label_share_test": zero_share, "groups": bound}
    out["runtime_s"] = time.time() - t0
    out["finished_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
    if primary:
        keep = ["const", "geth", "last", "ema", "rollq", "gbm_raw", "lqr_raw", "split_conf", "aci", "rc6_aci", "qt",
                "rc3_qt", "rc6_qt"] + [f"dtaci_s{s}" for s in SEEDS]
        m = np.zeros(len(Y), bool); m[i0:] = True
        np.savez_compressed(ROOT / "results" / chain / f"arrays_p{p}_k{k}_a{alpha}.npz", block=d["block"][m], Y=Y[m],
                            ts=ts[m], g6=g6[m], test=te[m], dev=dv[m], **{nm: tips[nm][m].astype(np.float32) for nm in keep},
                            **{"cov_" + nm: (np.rint(tips[nm][m] * 1e9) >= Yw[m]) for nm in keep})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chain"); ap.add_argument("--cells", default="all")
    a = ap.parse_args()
    core.set_chain(a.chain)
    d = load(a.chain)
    (ROOT / "results" / a.chain).mkdir(parents=True, exist_ok=True)
    cache = {"periods": periods(a.chain, d["block"])}
    if a.cells == "all":
        cells = [(p, k, al) for p in [25, 50] for k in [1, 3, 10] for al in [0.2, 0.1, 0.05]]
    else:
        cells = [tuple(float(x) if "." in x else int(x) for x in c.split(":")) for c in a.cells.split(",")]
    for (p, k, al) in cells:
        f = ROOT / "results" / a.chain / f"cell_p{p}_k{k}_a{al}.json"
        if f.exists():
            print("skip", f.name, flush=True); continue
        primary = (p == 25 and k == 3 and al == 0.1)
        res = run_cell(a.chain, d, cache, p, k, al, primary)
        f.write_text(json.dumps(res, indent=1))
        mm = res["methods"]
        print(f"{a.chain} p{p} k{k} a{al} ({res['runtime_s']:.0f}s): " + " ".join(
            f"{nm}={mm[nm]['coverage']:.3f}/{mm[nm]['mean_tip']:.4g}" for nm in ["geth", "rollq", "gbm_raw", "split_conf", "aci", "dtaci_s0", "qt", "rc6_qt"]), flush=True)


if __name__ == "__main__":
    main()
