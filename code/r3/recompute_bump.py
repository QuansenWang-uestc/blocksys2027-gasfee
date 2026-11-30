"""Independent check of the POST HOC mempool baselines: plain-Python re-implementation of the limit/RBF policy on the
first N decisions of each run (compared element-wise with the stored npz), and re-aggregation of the stored per-decision
arrays into the headline numbers (miss, Ebb saving) compared with eval_*.json and numbers.tex."""
import sys, json, math, re, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "code" / "r3")); sys.path.insert(0, str(ROOT / "code" / ".pydeps"))
import posthoc_bump as pb, sim
NUM = dict(re.findall(r"\\defres\{([^}]*)\}\{([^}]*)\}", (ROOT / "manuscript/numbers.tex").read_text()))
def py_policy(idx, lF, R5, base, delta, K, alpha, eta, cap, rho, kappa, m, N):
    miss = []; cost = []; th = 0.0
    for t in range(N):
        if t - K >= 0:
            th = min(cap, max(-cap, th + eta * (miss[t - K] - alpha)))
        s = int(idx[t]); c1 = math.ceil(rho * math.exp(lF[s] + delta[t, K]) * 1e9 - 1e-6)
        M = base[s + 1] * (1 + kappa) if kappa < 50 else float("inf"); got = None
        for i in range(1, K - m + 1):
            b = base[s + i]
            if M >= b:
                eff = min(c1, math.floor((M - b) * 1e9)) if M != float("inf") else c1
                if eff >= R5[s + i]: got = (0, b + eff / 1e9); break
        if got: miss.append(0); cost.append(got[1]); continue
        j2 = K - m + 1; c2 = max(math.ceil((math.exp(lF[s + j2 - 1] + delta[t, m] + th) - sim.EPS) * 1e9 - 1e-6), math.ceil(1.1 * c1))
        for i in range(j2, K + 1):
            if c2 >= R5[s + i]: got = (0, base[s + i] + c2 / 1e9); break
        if got: miss.append(0); cost.append(got[1])
        else: miss.append(1); cost.append(base[s + K + 1] + c2 / 1e9)
    return np.array(miss), np.array(cost)
bad = 0; n = 0
for tag in ["dA", "dB", "H1", "H2", "H1a01", "H2a01"]:
    e = json.loads((ROOT / f"results/r3/posthoc/bump/eval_{tag}.json").read_text()); rundir = ROOT / e["rundir"]
    A, blk, idx, D, K, alpha, eta = pb.setup(rundir); L = np.load(rundir / "lsm.npz"); cl = (L["base"] + L["tip"]).astype(float)
    for nm, p in e["params"].items():
        Z = np.load(ROOT / f"results/r3/posthoc/bump/{tag}_{nm}.npz"); N = 3000
        mi, co = py_policy(idx, A["lF"], A["Rw"], A["base_fee"].astype(float), D, K, alpha, eta, 12.0, p["rho"], p["kappa"], p["m"], N)
        ok1 = np.array_equal(mi, Z["miss"][:N]) and np.allclose(co, Z["cost"][:N], rtol=0, atol=1e-9)
        sav = 100 * (1 - cl.sum() / Z["cost"].sum()); ok2 = abs(sav - e["policies"][nm]["ebb_vs_pct"]) < 1e-9 and abs(Z["miss"].mean() - e["policies"][nm]["miss"]) < 1e-12
        ok3 = NUM.get(f"phB{tag}_{nm}_vs") == f"{sav:.2f}" and NUM.get(f"phB{tag}_{nm}_miss") == f"{100 * Z['miss'].mean():.1f}"
        n += 3; bad += (not ok1) + (not ok2) + (not ok3)
        print(tag, nm, "reimpl" if ok1 else "REIMPL-FAIL", "agg" if ok2 else "AGG-FAIL", "numbers" if ok3 else f"NUM-FAIL {NUM.get(f'phB{tag}_{nm}_vs')} vs {sav:.2f}")
print(f"recompute_bump: {n} checks, {bad} not ok")
