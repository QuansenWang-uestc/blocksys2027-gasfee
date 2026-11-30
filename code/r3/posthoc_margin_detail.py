"""POST HOC: where the proxy-margin inclusions come from (explains the margin asymmetry between Ebb and immediate broadcast),
and the margin-adjusted miss of the wallet-tip baseline (posthoc_wallet.py tip, median of R50w over 20 blocks).
For each policy in <rundir>: share of proxy inclusions with tip/R5 in [1,1.1) split by the horizon h = K - j* + 1 left at
broadcast, and by whether the inclusion block is the first pending block (incl == j*).
Wallet: same margin-adjusted miss as proxy_adjusted.py (Dumpster curve of <day>).
Usage: posthoc_margin_detail.py <tag> <rundir> <arr.npz> <K> <day>. Output: results/r3/posthoc/margin_detail_<tag>.json"""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
tag, d, arr, K, day = sys.argv[1], ROOT / sys.argv[2], np.load(ROOT / sys.argv[3]), int(sys.argv[4]), sys.argv[5]
blk_all = arr["block"]; R5 = arr["R5w"].astype(float); gu = arr["gas_used"].astype(float)
pm = json.loads((ROOT / "results/r3/posthoc" / f"proxy_margin_{day}.json").read_text())
edges = np.array([b["lo"] for b in pm["bins"]] + [pm["bins"][-1]["hi"]])
out = {"tag": tag, "rundir": str(d.relative_to(ROOT)), "day": day, "policies": {}}


def adj(s, j, c):
    r = {}
    for curve in ["ever", "all"]:
        q = np.array([b[f"incl_next_{curve}"] for b in pm["bins"]]); pmiss = np.ones(len(s))
        for i in range(1, K + 1):
            Ri = R5[s + i]; ok = (j <= i) & (c >= Ri)
            ratio = np.where(Ri > 0, c / np.maximum(Ri, 1.0), 1e9)
            b = np.clip(np.searchsorted(edges, ratio, side="right") - 1, 0, len(q) - 1)
            pmiss = np.where(ok, pmiss * (1 - q[b]), pmiss)
        r[f"adj_miss_{curve}"] = float(pmiss.mean())
    return r


for name in ["immediate", "threshold", "lsm"]:
    z = np.load(d / f"{name}.npz"); s = np.searchsorted(blk_all, z["block"]); j = z["jstar"].astype(int)
    c = np.rint(z["tip"] * 1e9); inc = z["incl"].astype(int); hit = inc > 0
    Rinc = R5[s[hit] + inc[hit]]; rr = c[hit] / np.maximum(Rinc, 1.0)
    marg = (rr >= 1.0) & (rr < 1.1) & (Rinc > 0); h = K - j[hit] + 1; first = inc[hit] == j[hit]
    res = {"share_incl_at_margin": float(marg.mean()), "by_h": {}}
    for lab, m in [("h=K", h == K), ("h=2..K-1", (h >= 2) & (h < K)), ("h=1", h == 1)]:
        res["by_h"][lab] = {"share_of_inclusions": float(m.mean()), "margin_share": float(marg[m].mean()) if m.any() else None}
    res["first_pending_block_share"] = float(first.mean())
    res["margin_share_first_block"] = float(marg[first].mean()); res["margin_share_later_block"] = float(marg[~first].mean()) if (~first).any() else None
    # gas used of the block before broadcast (a low value means the base fee is falling)
    gprev = gu[s[hit] + j[hit] - 1]
    res["mean_gasused_before_broadcast"] = float(gprev.mean())
    res["median_tip_over_R5_incl"] = float(np.median(rr[Rinc > 0]))
    out["policies"][name] = res
# wallet tip (as posthoc_wallet.py, q = 50)
z = np.load(d / "immediate.npz"); s = np.searchsorted(blk_all, z["block"])
lo = int(s.min()) - 19; hi = int(s.max()) + 1
c = np.ceil(pd.Series(arr["R50w"].astype(float)[lo:hi]).rolling(20).median().values[s - lo])
inc = np.full(len(s), -1)
for i in range(K, 0, -1):
    inc = np.where(c >= R5[s + i], i, inc)
hit = inc > 0; Rinc = R5[s[hit] + inc[hit]]; rr = c[hit] / np.maximum(Rinc, 1.0)
w = {"proxy_miss": float((~hit).mean()), "share_incl_at_margin": float(((rr >= 1) & (rr < 1.1) & (Rinc > 0)).mean())}
w.update(adj(s, np.ones(len(s), int), c)); out["wallet_p50"] = w
p = ROOT / "results/r3/posthoc" / f"margin_detail_{tag}.json"; p.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
