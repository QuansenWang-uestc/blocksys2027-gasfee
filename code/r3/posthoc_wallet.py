"""POST HOC (after the confirmatory runs): immediate broadcast with a realistic wallet tip.
A wallet that follows the common eth_feeHistory heuristic broadcasts at once (step 1) with a tip equal to the median,
over the last 20 blocks, of the gas-weighted q-th reward percentile of each block (q = 50: the usual "medium" setting;
q = 25 and 75 as low and high settings). No calibrator: the tip does not react to misses, as in today's wallets.
Inclusion and charging follow sim.py exactly: included in the first block i in t+1..t+K with tip >= R5_i (the same
proxy as all other policies); a miss pays base_{t+K+1} + tip. The decisions are those of the run in <rundir>.
Ebb's costs (lsm.npz of <rundir>) are compared with a paired day-block bootstrap (7,200-block days, 2,000 resamples,
seed 0), as in stats_r3.py.
Self-check: with the tip of <rundir>/immediate.npz the same code reproduces that file's inclusion, miss and cost.
Optional <rundir_strict>: a run with alpha = 0.01 on the same decisions; its Ebb is compared with the wallet as well.
Usage: posthoc_wallet.py <tag> <arr.npz> <rundir> <K> [<rundir_strict>]. Output: results/r3/posthoc/wallet_<tag>.json"""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
tag, arr, rundir, K = sys.argv[1], ROOT / sys.argv[2], ROOT / sys.argv[3], int(sys.argv[4])
A = np.load(arr); blk_all = A["block"]; base = A["base_fee"].astype(np.float64); R5 = A["R5w"].astype(np.float64)
L = np.load(rundir / "lsm.npz"); I = np.load(rundir / "immediate.npz")
s = np.searchsorted(blk_all, L["block"]); assert np.array_equal(blk_all[s], L["block"]) and np.array_equal(I["block"], L["block"])


def run(c):
    """c: tip in wei per decision (broadcast at step 1). Returns incl step (-1 = miss), paid base, paid tip (gwei)."""
    incl = np.full(len(s), -1, np.int64)
    for i in range(K, 0, -1):                          # first block that accepts the tip
        incl = np.where(c >= R5[s + i], i, incl)
    pb = np.where(incl > 0, base[s + np.maximum(incl, 1)], base[s + K + 1])
    return incl, pb, c / 1e9


# self-check against the simulator's immediate policy (same proxy and charging)
ci_ = np.rint(I["tip"] * 1e9); inc0, pb0, pt0 = run(ci_)
chk = {"incl_equal": float((np.where(inc0 > 0, inc0, -1) == I["incl"]).mean()), "miss_equal": float(((inc0 < 0) == (I["miss"] == 1)).mean()),
       "max_abs_cost_diff": float(np.abs(pb0 + pt0 - I["base"] - I["tip"]).max())}
cl = (L["base"] + L["tip"]).astype(np.float64); day = (L["block"] - L["block"][0]) // 7200; nd = int(day.max()) + 1
sx = np.bincount(day, weights=cl, minlength=nd); idx = np.random.default_rng(0).integers(0, nd, size=(2000, nd))
cim = (I["base"] + I["tip"]).astype(np.float64)
out = {"tag": tag, "rundir": str(rundir.relative_to(ROOT)), "K": K, "n": int(len(s)), "n_days": nd, "self_check": chk,
       "ebb": {"cost": float(cl.mean()), "miss": float(L["miss"].mean())},
       "immediate_calibrated": {"cost": float(cim.mean()), "miss": float(I["miss"].mean()), "tip_share": float(I["tip"].mean() / cim.mean())},
       "wallet": {}}
S = None
if len(sys.argv) > 5:
    S = np.load(ROOT / sys.argv[5] / "lsm.npz"); assert np.array_equal(S["block"], L["block"])
    cs = (S["base"] + S["tip"]).astype(np.float64); ss = np.bincount(day, weights=cs, minlength=nd)
    out["ebb_strict"] = {"rundir": sys.argv[5], "cost": float(cs.mean()), "miss": float(S["miss"].mean())}
for q in [25, 50, 75]:
    Rq = A[f"R{q}w"].astype(np.float64)
    # rolling 20-block median up to and including block t (known when deciding after block t)
    lo = int(s.min()) - 19; hi = int(s.max()) + 1
    medall = pd.Series(Rq[lo:hi]).rolling(20).median().values   # medall[k]: blocks lo+k-19 .. lo+k
    c = np.ceil(medall[s - lo])
    inc, pb, pt = run(c); cw = pb + pt; miss = inc < 0
    sy = np.bincount(day, weights=cw, minlength=nd); bs = 100 * (1 - sx[idx].sum(1) / sy[idx].sum(1))
    out["wallet"][f"p{q}"] = {"cost": float(cw.mean()), "miss": float(miss.mean()), "tip_mean": float(pt.mean()), "base_mean": float(pb.mean()),
                              "tip_share": float(pt.mean() / cw.mean()),
                              "ebb_saving_pct": float(100 * (1 - sx.sum() / sy.sum())),
                              "ebb_ci95_pct": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                              "ebb_day_win": float((sx < sy).mean()),
                              "imm_calibrated_saving_pct": float(100 * (1 - cim.sum() / cw.sum())),
                              "mean_delay_blocks": float(np.where(miss, K + 1, inc).mean())}
    if S is not None:
        bs2 = 100 * (1 - ss[idx].sum(1) / sy[idx].sum(1))
        out["wallet"][f"p{q}"].update({"ebb_strict_saving_pct": float(100 * (1 - ss.sum() / sy.sum())),
                                       "ebb_strict_ci95_pct": [float(np.quantile(bs2, 0.025)), float(np.quantile(bs2, 0.975))],
                                       "ebb_strict_day_win": float((ss < sy).mean())})
out_dir = ROOT / "results" / "r3" / "posthoc"; out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / f"wallet_{tag}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
