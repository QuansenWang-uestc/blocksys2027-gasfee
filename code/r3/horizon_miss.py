"""Miss rate by remaining horizon at broadcast (h = K - jstar + 1) for each policy in a run directory. Output JSON."""
import sys, json, numpy as np
from pathlib import Path
d = Path(sys.argv[1]); K = int(sys.argv[2]); out = {}
for f in sorted(d.glob("*.npz")):
    z = np.load(f); h = K - z["jstar"].astype(int) + 1; m = z["miss"]
    r = {}
    for hh in range(1, K + 1):
        sel = h == hh
        if sel.sum():
            r[str(hh)] = {"n": int(sel.sum()), "share": float(sel.mean()), "miss": float(m[sel].mean())}
    big = [v["miss"] for v in r.values() if v["share"] >= 0.01]
    out[f.stem] = {"by_h": r, "overall_miss": float(m.mean()), "worst_miss_h_share>=1%": float(max(big)) if big else None,
                   "miss_h<=2": float(m[h <= 2].mean()) if (h <= 2).any() else None, "share_h<=2": float((h <= 2).mean())}
(d / "horizon_miss.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, "overall", round(v["overall_miss"], 4), "worst(h share>=1%)", v["worst_miss_h_share>=1%"] and round(v["worst_miss_h_share>=1%"], 4),
          "miss(h<=2)", v["miss_h<=2"] and round(v["miss_h<=2"], 4), "share(h<=2)", round(v["share_h<=2"], 4))
