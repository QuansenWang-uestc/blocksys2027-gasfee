"""Round 3: write results/r3/holdout_build.json and the H2 array (dev arrays + tail, contiguous). Prints counts/hashes only."""
import json, hashlib, sys, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data"
h1 = np.load(D / "r3_holdout_merge_w.npz"); tail = np.load(D / "r3_tail_only_w.npz"); dev = np.load(D / "r3_eth_w.npz")
assert dev["block"][-1] + 1 == tail["block"][0], "tail not contiguous with dev"
assert (np.diff(h1["block"]) == 1).all() and (np.diff(tail["block"]) == 1).all()
assert h1["block"][-1] < dev["block"][0], "H1 overlaps dev"
cat = {k: np.concatenate([dev[k], tail[k]]) for k in dev.files}
np.savez(D / "r3_holdout_tail_w.npz", **cat)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
res = {"H1": {"file": "data/r3_holdout_merge_w.npz", "first": int(h1["block"][0]), "last": int(h1["block"][-1]), "n": int(len(h1["block"])),
              "sha256": sha(D / "r3_holdout_merge_w.npz")},
       "H2": {"file": "data/r3_holdout_tail_w.npz", "tail_first": int(tail["block"][0]), "last": int(tail["block"][-1]),
              "n_tail": int(len(tail["block"])), "sha256": sha(D / "r3_holdout_tail_w.npz")},
       "dev_overlap": "none (H1 ends before 18,800,000; tail starts at 26,445,184)"}
(ROOT / "results" / "r3").mkdir(parents=True, exist_ok=True)
(ROOT / "results" / "r3" / "holdout_build.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res))
