"""POST-HOC: accuracy of the p5 inclusion proxy at its decision margin (Mempool Dumpster, CC-0).
For every public EIP-1559 transaction (all types on 2023-11-15, which has no type column) that could afford the base fee of the
first block after it was first seen, r = effective tip / R5 of that block. We report the realised next-block inclusion rate
in fine bins of r around 1, (a) over all such transactions and (b) over transactions included at some point (the
conditioning used in Table 4), to expose the selection effect of (b).
Usage: proxy_margin.py <day> <arr.npz>. Output: results/r3/posthoc/proxy_margin_<day>.json"""
import sys, json, zipfile, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
day, arr = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(ROOT / "data" / "mempool_dumpster" / f"{day}.csv.zip")
hdr = pd.read_csv(z.open(z.namelist()[0]), nrows=0).columns; HAS_TYPE = "tx_type" in hdr
df = pd.read_csv(z.open(z.namelist()[0]), usecols=["timestamp_ms", "gas_tip_cap", "gas_fee_cap", "included_at_block_height",
                 "included_block_timestamp_ms"] + (["tx_type"] if HAS_TYPE else []), dtype={"gas_tip_cap": float, "gas_fee_cap": float})
d = np.load(ROOT / arr); blk = d["block"]
inc = df[df.included_at_block_height > 0]
bt = inc.groupby("included_at_block_height").included_block_timestamp_ms.first().sort_index()
hts = bt.index.values; tms = bt.values
df = df[((df.tx_type == 2) if HAS_TYPE else True) & (df.timestamp_ms >= tms[0]) & (df.timestamp_ms < tms[-1] - 15 * 60_000)].copy()
pos = np.searchsorted(tms, df.timestamp_ms.values, side="right") - 1
df["head"] = hts[pos]; o = df["head"].values - blk[0]
ok = (o >= 1) & (o + 30 < len(blk)); df = df[ok]; o = o[ok]
BFw = np.rint(d["base_fee"] * 1e9); R5 = d["R5w"].astype(float)
tip = df.gas_tip_cap.values; cap = df.gas_fee_cap.values
afford = cap >= BFw[o + 1]
act1 = (df.included_at_block_height.values > 0) & (df.included_at_block_height.values - df["head"].values <= 1)
ever = df.included_at_block_height.values > 0
r = np.minimum(tip, cap - BFw[o + 1]) / np.maximum(R5[o + 1], 1.0)
zero = R5[o + 1] == 0
edges = [0, 0.5, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 1.5, 2.0, 1e12]
res = {"day": day, "n_afford": int(afford.sum()), "share_R5_zero": float(zero[afford].mean()), "bins": []}
for lo, hi in zip(edges[:-1], edges[1:]):
    m = afford & (r >= lo) & (r < hi) & ~zero
    me = m & ever
    res["bins"].append({"lo": lo, "hi": hi, "n_all": int(m.sum()), "incl_next_all": float(act1[m].mean()) if m.any() else None,
                        "n_ever": int(me.sum()), "incl_next_ever": float(act1[me].mean()) if me.any() else None})
m = afford & (r >= 1.0) & (r < 1.1) & ~zero
res["margin_1_1.1"] = {"n_all": int(m.sum()), "incl_next_all": float(act1[m].mean()), "incl_next_ever": float(act1[m & ever].mean())}
m = afford & (r >= 0.9) & (r < 1.0) & ~zero
res["below_0.9_1"] = {"n_all": int(m.sum()), "incl_next_all": float(act1[m].mean()), "incl_next_ever": float(act1[m & ever].mean())}
out = ROOT / "results" / "r3" / "posthoc"; out.mkdir(parents=True, exist_ok=True)
(out / f"proxy_margin_{day}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res)[:2500])
