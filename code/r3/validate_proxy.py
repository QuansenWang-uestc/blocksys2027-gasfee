"""Validate the competitive-inclusion proxy against real inclusion (Flashbots Mempool Dumpster, CC-0).
For each public EIP-1559 tx first seen while block t was the chain head, the proxy predicts inclusion in the
first block i>t with feecap >= base_i and min(tipcap, feecap-base_i) >= the <pct>-th gas-weighted reward percentile of block i.
Output: results/r3/proxy_validation_<day>_p<pct>.json"""
import sys, json, zipfile, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
day = sys.argv[1]; PCT = int(sys.argv[2]) if len(sys.argv) > 2 else 25
arr = sys.argv[3] if len(sys.argv) > 3 else str(ROOT / "data" / "r3_eth_w.npz")
z = zipfile.ZipFile(ROOT / "data" / "mempool_dumpster" / f"{day}.csv.zip")
hdr = pd.read_csv(z.open(z.namelist()[0]), nrows=0).columns
HAS_TYPE = "tx_type" in hdr     # older archive days have no type column: then all types are used (legacy: tip cap = fee cap = gas price)
df = pd.read_csv(z.open(z.namelist()[0]), usecols=["timestamp_ms", "gas_tip_cap", "gas_fee_cap", "included_at_block_height",
                 "included_block_timestamp_ms"] + (["tx_type"] if HAS_TYPE else []), dtype={"gas_tip_cap": float, "gas_fee_cap": float})
d = np.load(arr); blk = d["block"]
inc = df[df.included_at_block_height > 0]
bt = inc.groupby("included_at_block_height").included_block_timestamp_ms.first().sort_index()
hts = bt.index.values; tms = bt.values
df = df[((df.tx_type == 2) if HAS_TYPE else True) & (df.timestamp_ms >= tms[0]) & (df.timestamp_ms < tms[-1] - 15 * 60_000)].copy()
pos = np.searchsorted(tms, df.timestamp_ms.values, side="right") - 1
df["head"] = hts[pos]                                    # last block sealed before first seen
o = df["head"].values - blk[0]
ok = (o >= 1) & (o + 30 < len(blk)); df = df[ok]; o = o[ok]
H = 25
BFw = np.rint(d["base_fee"] * 1e9)                       # base fee in wei
R25 = d[f"R{PCT}w"].astype(float); GU = d["gas_used"]
tip = df.gas_tip_cap.values; cap = df.gas_fee_cap.values
proxy = np.full(len(df), H + 1)
for j in range(H, 0, -1):
    i = o + j
    eff = np.minimum(tip, cap - BFw[i])
    hit = (cap >= BFw[i]) & (eff >= R25[i])
    proxy[hit] = j
act = np.where(df.included_at_block_height.values > 0, df.included_at_block_height.values - df["head"].values, H + 1)
act = np.clip(act, 1, H + 1)        # inclusion in the head block itself (seen late) counts as 1
reg = np.where(GU[o] < 0.5, 0, np.where(GU[o] < 0.95, 1, 2))
afford = cap >= BFw[o + 1] * 1.0
res = {"day": day, "pct": PCT, "tx_types": "type 2 only" if HAS_TYPE else "all (no type column in archive)", "n_tx_type2": int(len(df)), "first_block": int(hts[0]), "last_block": int(hts[-1])}
for k in [1, 3, 5, 10]:
    P = proxy <= k; A = act <= k
    r = {"agree": float((P == A).mean()), "P(act|proxy)": float(A[P].mean()), "P(act|~proxy)": float(A[~P].mean()),
         "P(proxy|act)": float(P[A].mean()), "share_proxy": float(P.mean()), "share_act": float(A.mean())}
    for g in range(3):
        mm = reg == g
        r[f"reg{g}"] = {"n": int(mm.sum()), "agree": float((P[mm] == A[mm]).mean()), "P(act|proxy)": float(A[mm & P].mean()),
                        "P(act|~proxy)": float(A[mm & ~P].mean())}
    res[f"k{k}"] = r
# same metrics restricted to transactions that were included at some point (removes replaced / never-valid transactions)
ev = df.included_at_block_height.values > 0
res["share_ever_included"] = float(ev.mean())
for k in [1, 3, 10]:
    P = (proxy <= k)[ev]; A = (act <= k)[ev]
    res[f"incl_k{k}"] = {"n": int(ev.sum()), "agree": float((P == A).mean()), "P(act|proxy)": float(A[P].mean()) if P.any() else None,
                         "P(proxy|act)": float(P[A].mean()) if A.any() else None}
# inclusion-in-next-block probability vs tip / p25(next block), affordable txs only
ratio = np.minimum(tip, cap - BFw[o + 1]) / np.maximum(R25[o + 1], 1.0)
bins = [0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.5, 2, 4, 1e9]
cb = pd.cut(ratio[afford], bins, right=False)
res["next_block_curve"] = {str(k): [float(v), int(c)] for k, v, c in zip(cb.categories, pd.Series(act[afford] <= 1).groupby(cb, observed=False).mean().values,
                                                                     pd.Series(act[afford] <= 1).groupby(cb, observed=False).size().values)}
out = ROOT / "results" / "r3"; out.mkdir(parents=True, exist_ok=True)
(out / f"proxy_validation_{day}_p{PCT}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res)[:1500])
