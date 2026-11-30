"""Motivation statistics on an array file: ACF of log base-fee increments (lags 1-12) and hindsight base-fee saving of
the cheapest block within the next K blocks vs block t+1, K = 1..30 (base fee only). Output JSON."""
import sys, json, numpy as np
src, out = sys.argv[1], sys.argv[2]
lo = int(sys.argv[3]) if len(sys.argv) > 3 else None; hi = int(sys.argv[4]) if len(sys.argv) > 4 else None
d = np.load(src); b = d["block"]; m = np.ones(len(b), bool)
if lo: m &= b >= lo
if hi: m &= b < hi
lB = np.log(d["base_fee"][m].astype(float)); x = np.diff(lB); x = x - x.mean()
acf = {l: float(np.dot(x[:-l], x[l:]) / np.dot(x, x)) for l in range(1, 13)}
n = len(lB) - 32; sav = {}
cur_min = lB[1:n + 1].copy()
for K in range(1, 31):
    if K > 1:
        cur_min = np.minimum(cur_min, lB[K:n + K])
    sav[K] = float((1 - np.exp(cur_min - lB[1:n + 1])).mean() * 100)
res = {"src": src.split("/")[-1], "first_block": int(b[m][0]), "last_block": int(b[m][-1]), "n": int(m.sum()),
       "acf": acf, "oracle_base_saving_pct": sav, "median_base_gwei": float(np.median(np.exp(lB)))}
open(out, "w").write(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ["first_block", "last_block", "n"]}), acf[1], sav[10])
