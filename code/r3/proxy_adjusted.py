"""POST-HOC: deadline-miss rates when the proxy's per-block inclusion is replaced by the realised
next-block inclusion rate measured in the Mempool Dumpster at the same tip/R5 ratio (proxy_margin.py bins).
For decision t with tip c, every block i in the remaining window with c >= R5_i (a proxy "hit") succeeds only with
probability q(c / R5_i); otherwise the transaction stays pending. Expected miss = mean over t of prod_i (1 - q_i).
Blocks with R5_i = 0 use the q of the top bin. Two curves: transactions ever included (optimistic) and all transactions (pessimistic).
Also reports the share of each policy's proxy inclusions that happen at the margin c / R5 in [1, 1.1).
Usage: proxy_adjusted.py <rundir> <arr.npz> <K> <dumpster_day>. Output: <rundir>/proxy_adjusted.json"""
import sys, json, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
d = Path(sys.argv[1]); arr = np.load(ROOT / sys.argv[2]); K = int(sys.argv[3]); day = sys.argv[4]
pm = json.loads((ROOT / "results/r3/posthoc" / f"proxy_margin_{day}.json").read_text())
edges = np.array([b["lo"] for b in pm["bins"]] + [pm["bins"][-1]["hi"]])
blk_all = arr["block"]; R5 = arr["R5w"].astype(float)
out = {"rundir": str(d), "day": day, "policies": {}}
for f in sorted(d.glob("*.npz")):
    z = np.load(f); s = np.searchsorted(blk_all, z["block"]); j = z["jstar"].astype(int); c = np.rint(z["tip"] * 1e9)
    res = {"proxy_miss": float(z["miss"].mean())}
    inc = z["incl"].astype(int); hit = inc > 0
    r_inc = c[hit] / np.maximum(R5[s[hit] + inc[hit]], 1.0)
    res["share_incl_at_margin"] = float(((r_inc >= 1.0) & (r_inc < 1.1) & (R5[s[hit] + inc[hit]] > 0)).mean())
    for curve in ["ever", "all"]:
        q = np.array([b[f"incl_next_{curve}"] for b in pm["bins"]])
        pmiss = np.ones(len(s))
        for i in range(1, K + 1):
            act = j <= i
            Ri = R5[s + i]; ok = act & (c >= Ri)
            ratio = np.where(Ri > 0, c / np.maximum(Ri, 1.0), 1e9)
            b = np.clip(np.searchsorted(edges, ratio, side="right") - 1, 0, len(q) - 1)
            pmiss = np.where(ok, pmiss * (1 - q[b]), pmiss)
        res[f"adj_miss_{curve}"] = float(pmiss.mean())
    out["policies"][f.stem] = res
(d / "proxy_adjusted.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
