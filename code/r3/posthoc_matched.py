"""POST HOC (after the confirmatory runs): Ebb at a stricter target against immediate broadcast at alpha = 0.1, H1.
Ebb at alpha = 0.05 (J3) has a lower margin-adjusted miss rate than immediate broadcast at alpha = 0.1 (J1)
(proxy_adjusted.json of both runs); this script gives its cost saving over that immediate broadcast (same decisions).
Output: results/r3/posthoc/matched_miss.json"""
import json, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; RES = ROOT / "results" / "r3"
a = np.load(RES / "confirm/H1/K10_a0.05_p5/lsm.npz"); b = np.load(RES / "confirm/H1/K10_a0.1_p5/immediate.npz")
assert np.array_equal(a["block"], b["block"])
ca = (a["base"] + a["tip"]).astype(float); cb = (b["base"] + b["tip"]).astype(float)
pa = json.loads((RES / "confirm/H1/K10_a0.05_p5/proxy_adjusted.json").read_text())["policies"]["lsm"]
pb = json.loads((RES / "confirm/H1/K10_a0.1_p5/proxy_adjusted.json").read_text())["policies"]["immediate"]
out = {"ebb_a005_vs_imm_a01_saving_pct": float(100 * (1 - ca.mean() / cb.mean())),
       "ebb_a005_adj_miss": [pa["adj_miss_ever"], pa["adj_miss_all"]], "imm_a01_adj_miss": [pb["adj_miss_ever"], pb["adj_miss_all"]]}
(RES / "posthoc" / "matched_miss.json").write_text(json.dumps(out, indent=1)); print(out)
