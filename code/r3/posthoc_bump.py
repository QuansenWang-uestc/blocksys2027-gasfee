"""POST HOC: EIP-1559-native "limit order + bump" and replace-by-fee (RBF) baselines under the same inclusion proxy.
Policy (parameters rho, kappa, m), decision after block s = t, deadline K:
  phase 1 (blocks s+1 .. s+K-m): broadcast at step 1 with tip c1 = ceil(rho * F_s * e^{delta_K}) wei and fee cap
     M = b_{s+1} * (1 + kappa) (kappa >= 50 encodes no cap; kappa < 0 waits for a lower base fee). In block i the effective tip is min(c1, M - b_i) (needs M >= b_i);
     the transaction is included if the effective tip >= R5_i and pays b_i + effective tip.
  phase 2 (if still pending after block s+K-m): replace at step j2 = K-m+1 with tip
     c2 = max(ceil(F_{s+j2-1} e^{delta_m + theta}), ceil(1.1 c1)) (replacement needs +10%) and a generous cap;
     included in the first block i in j2..K with c2 >= R5_i, paying b_i + c2. Otherwise a miss, charged b_{s+K+1} + c2.
  theta: one calibrator on the overall miss indicator, theta <- clip(theta + eta (e - alpha)), fed when each deadline
     passes (phase-1 inclusions count as e = 0), so the overall miss rate is matched to alpha like the other policies.
delta: recomputed per refit segment exactly as run_eval.py (sim.horizon_offsets on the same training window).
"limit order": kappa < 50; "RBF": kappa >= 50 (no cap).
Usage:
  posthoc_bump.py grid <tag> <rundir>                 -> results/r3/posthoc/bump/grid_<tag>.json (development windows)
  posthoc_bump.py eval <tag> <rundir> <params.json>   -> results/r3/posthoc/bump/eval_<tag>.json (paired day-block bootstrap vs Ebb)"""
import sys, json, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "r3")); sys.path.insert(0, str(ROOT / "code" / ".pydeps"))
import sim
from numba import njit


@njit(cache=True)
def _bump(idx, lF, R5, base, delta, K, alpha, eta, cap, rho, kappa, m):
    n = len(idx); miss = np.zeros(n, np.int8); cost = np.zeros(n); incl = np.full(n, -1, np.int64); ph2 = np.zeros(n, np.int8)
    th = 0.0
    for t in range(n):
        tt = t - K
        if tt >= 0:
            th += eta * (miss[tt] - alpha)
            if th > cap: th = cap
            if th < -cap: th = -cap
        s = idx[t]
        c1 = np.ceil(rho * np.exp(lF[s] + delta[t, K]) * 1e9 - 1e-6)
        M = base[s + 1] * (1.0 + kappa) if kappa < 50 else 1e300
        got = -1
        for i in range(1, K - m + 1):
            b = base[s + i]
            if M >= b:
                eff = min(c1, np.floor((M - b) * 1e9))
                if eff >= R5[s + i]:
                    got = i; cost[t] = b + eff / 1e9; break
        if got > 0:
            incl[t] = got; continue
        ph2[t] = 1; j2 = K - m + 1
        c2 = np.ceil((np.exp(lF[s + j2 - 1] + delta[t, m] + th) - sim_eps) * 1e9 - 1e-6)
        c2 = max(c2, np.ceil(1.1 * c1))
        for i in range(j2, K + 1):
            if c2 >= R5[s + i]:
                got = i; break
        if got > 0:
            incl[t] = got; cost[t] = base[s + got] + c2 / 1e9
        else:
            miss[t] = 1; cost[t] = base[s + K + 1] + c2 / 1e9
    return miss, cost, incl, ph2


sim_eps = sim.EPS


def setup(rundir):
    sm = json.loads((rundir / "summary.json").read_text()); a = sm["args"]
    A = sim.load(ROOT / a["arr"], a["pct"]); blk = A["block"]; K = a["K"]
    i_lo = int(np.searchsorted(blk, a["lo"])); i_hi = int(np.searchsorted(blk, a["hi"]))
    idx = np.arange(i_lo, i_hi); D = np.zeros((len(idx), K + 1))
    for s0 in range(i_lo, i_hi, a["every"]):
        s1 = min(s0 + a["every"], i_hi); s_tr = np.arange(s0 - a["tr"], s0 - K - 2, a["stride"])
        D[s0 - i_lo:s1 - i_lo] = sim.horizon_offsets(A, s_tr, K, a["alpha"])
    for seg, rec in zip(range(i_lo, i_hi, a["every"]), sm["segments"]):      # self-check against the stored deltas
        assert np.allclose(D[seg - i_lo], rec["delta"], atol=6e-5)
    return A, blk, idx, D, K, a["alpha"], a["eta"]


def run(A, idx, D, K, alpha, eta, rho, kappa, m):
    return _bump(idx.astype(np.int64), A["lF"], A["Rw"], A["base_fee"].astype(np.float64), D, K, alpha, eta, 12.0,
                 float(rho), float(kappa), int(m))


GRID = [(r, k, m) for r in [0.25, 0.5, 1.0, 2.0, 4.0] for k in [-0.1, -0.05, -0.02, 0.0, 0.02, 0.05, 0.1, 0.25, 99.0] for m in [1, 2, 3, 5, 7]]
if __name__ == "__main__":
    mode, tag, rundir = sys.argv[1], sys.argv[2], ROOT / sys.argv[3]
    A, blk, idx, D, K, alpha, eta = setup(rundir)
    I = np.load(rundir / "immediate.npz"); L = np.load(rundir / "lsm.npz")
    ci = (I["base"] + I["tip"]).astype(float); cl = (L["base"] + L["tip"]).astype(float)
    out_dir = ROOT / "results/r3/posthoc/bump"; out_dir.mkdir(parents=True, exist_ok=True)
    if mode == "grid":
        res = []
        for r, k, m in GRID:
            miss, cost, incl, ph2 = run(A, idx, D, K, alpha, eta, r, k, m)
            res.append({"rho": r, "kappa": k, "m": m, "cost": float(cost.mean()), "miss": float(miss.mean()), "phase2": float(ph2.mean()),
                        "sav_vs_imm_pct": float(100 * (1 - cost.mean() / ci.mean())), "ebb_vs_pct": float(100 * (1 - cl.mean() / cost.mean()))})
        (out_dir / f"grid_{tag}.json").write_text(json.dumps({"rundir": str(rundir.relative_to(ROOT)), "ebb_cost": float(cl.mean()),
                                                              "imm_cost": float(ci.mean()), "grid": res}, indent=1))
        best = sorted(res, key=lambda x: x["cost"])[:5]; print(json.dumps(best, indent=1))
    else:
        P = json.loads(Path(sys.argv[4]).read_text()); out = {"rundir": str(rundir.relative_to(ROOT)), "params": P, "policies": {}}
        day = (L["block"] - L["block"][0]) // 7200; nd = int(day.max()) + 1
        sx = np.bincount(day, weights=cl, minlength=nd); ix = np.random.default_rng(0).integers(0, nd, size=(2000, nd))
        for name, p in P.items():
            miss, cost, incl, ph2 = run(A, idx, D, K, alpha, eta, p["rho"], p["kappa"], p["m"])
            sy = np.bincount(day, weights=cost, minlength=nd); bs = 100 * (1 - sx[ix].sum(1) / sy[ix].sum(1))
            out["policies"][name] = {"cost": float(cost.mean()), "miss": float(miss.mean()), "phase2": float(ph2.mean()),
                                     "sav_vs_imm_pct": float(100 * (1 - cost.mean() / ci.mean())),
                                     "ebb_vs_pct": float(100 * (1 - sx.sum() / sy.sum())),
                                     "ebb_ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                                     "ebb_daywin": float((sx < sy).mean())}
            np.savez_compressed(out_dir / f"{tag}_{name}.npz", block=blk[idx], miss=miss, cost=cost, incl=incl.astype(np.int8), ph2=ph2)
        out["ebb_miss"] = float(L["miss"].mean())
        (out_dir / f"eval_{tag}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
