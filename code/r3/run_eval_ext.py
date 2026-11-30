"""POST-HOC copy of the frozen run_eval.py that adds the baselines of policies_ext.py.
Identical data handling, refit schedule, tip rule and calibrators; output directory suffix "_ext".
Round 3 evaluation driver: rolling refits (matured data only), all broadcast policies + shared tip/deadline calibrator.
Usage: run_eval.py <arrays.npz> <lo_block> <hi_block> <K> <alpha> <outdir> [--tr 750000] [--every 250000] [--stride 3] [--eta 0.05] [--feat rich]
Writes <outdir>/K<K>_a<alpha>/<policy>.npz (per-decision block, jstar, miss, tip, base, incl) and summary.json."""
import argparse, json, time, numpy as np, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim, policies as P, policies_ext as X

ap = argparse.ArgumentParser()
ap.add_argument("arr"); ap.add_argument("lo", type=int); ap.add_argument("hi", type=int); ap.add_argument("K", type=int)
ap.add_argument("alpha", type=float); ap.add_argument("outdir")
ap.add_argument("--tr", type=int, default=750_000); ap.add_argument("--every", type=int, default=250_000)
ap.add_argument("--stride", type=int, default=3); ap.add_argument("--eta", type=float, default=0.05)
ap.add_argument("--feat", default="rich"); ap.add_argument("--pct", type=int, default=25); ap.add_argument("--shared_theta", action="store_true"); ap.add_argument("--policies", default="immediate,lsm_lin,gasrule,gas_ema,thr_step,forecast")
a = ap.parse_args()
A = sim.load(a.arr, a.pct); blk = A["block"]; K = a.K
feat = P.Feat(A, rich=(a.feat == "rich"))
i_lo = int(np.searchsorted(blk, a.lo)); i_hi = int(np.searchsorted(blk, a.hi))
assert i_lo - a.tr - 7200 * 3 >= 0, "not enough history before lo for the first training window"
assert i_hi + K + 2 <= len(blk)
pols = a.policies.split(",")
idx = np.arange(i_lo, i_hi); n = len(idx)
J = {p: np.zeros(n, np.int64) for p in pols}; D = np.zeros((n, K + 1)); log = []
seg_starts = list(range(i_lo, i_hi, a.every))
for g, s0 in enumerate(seg_starts):
    s1 = min(s0 + a.every, i_hi); t0 = time.time()
    s_tr = np.arange(s0 - a.tr, s0 - K - 2, a.stride)            # matured: whole window before s0
    delta = sim.horizon_offsets(A, s_tr, K, a.alpha)
    seg = np.arange(s0, s1); o = seg - i_lo
    D[o] = delta
    rec = {"seg": g, "first_block": int(blk[s0]), "last_block": int(blk[s1 - 1]), "delta": delta.round(4).tolist()}
    for p in pols:
        if p == "immediate": J[p][o] = 1
        elif p == "dip": J[p][o] = P.dip_rule(A, seg, K)
        elif p == "threshold":
            prm = P.fit_threshold(A, s_tr, K, delta); rec["threshold"] = prm; J[p][o] = P.apply_threshold(A, seg, K, prm)
        elif p == "lsm":
            models = P.fit_lsm(A, feat, s_tr, K, delta); J[p][o] = P.apply_lsm(feat, models, seg, K)
        elif p == "lsmc":
            models = P.fit_lsm_cls(A, feat, s_tr, K, delta); J[p][o] = P.apply_lsm_cls(feat, models, seg, K)
        elif p == "oracle": J[p][o] = P.oracle(A, seg, K, delta)
        elif p == "lsm_lin":
            m = X.fit_lsm_lin(A, feat, s_tr, K, delta); J[p][o] = X.apply_models(feat, m, seg, K)
        elif p == "gasrule":
            g = X.fit_gasrule(A, s_tr, K, delta); rec["gasrule"] = g; J[p][o] = X.apply_gasrule(A, seg, K, g)
        elif p == "gas_ema":
            h = P.fit_threshold(A, s_tr, K, delta)[0]
            prm = X.fit_gas_ema(A, s_tr, K, delta, h); rec["gas_ema"] = prm; J[p][o] = X.apply_gas_ema(A, seg, K, prm)
        elif p == "thr_step":
            prm = X.fit_thr_step(A, s_tr, K, delta); rec["thr_step"] = [prm[0], {str(k): v for k, v in prm[1].items()}]; J[p][o] = X.apply_thr_step(A, seg, K, prm)
        elif p == "forecast":
            m = X.fit_forecast(A, feat, s_tr, K, delta); J[p][o] = X.apply_models(feat, m, seg, K)
    rec["sec"] = round(time.time() - t0, 1); log.append(rec); print(json.dumps(rec), flush=True)
out = Path(a.outdir) / f"K{K}_a{a.alpha}_p{a.pct}{'_shared' if a.shared_theta else ''}_ext"; out.mkdir(parents=True, exist_ok=True)
summ = {"args": vars(a), "segments": log, "policies": {}}
for p in pols:
    r = sim.simulate(A, idx, J[p], D, K, a.alpha, a.eta, per_h=not a.shared_theta)
    np.savez_compressed(out / f"{p}.npz", block=blk[idx], jstar=J[p].astype(np.int8), miss=r[0], tip=r[1], base=r[2], incl=r[3].astype(np.int8))
    summ["policies"][p] = sim.summarize(r); print(p, json.dumps(summ["policies"][p]), flush=True)
ref = summ["policies"].get("immediate", {}).get("cost_mean")
if ref:
    for p in pols:
        summ["policies"][p]["saving_vs_immediate_pct"] = 100 * (1 - summ["policies"][p]["cost_mean"] / ref)
(out / "summary.json").write_text(json.dumps(summ, indent=1))
print("DONE", out)
