"""Round 3: slim per-block arrays (float32) for fast iteration. Reads data/<chain>_fees.npz (dev data)."""
import numpy as np, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "eth_fees.npz"
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "r3_eth_slim.npz"
d = np.load(src)
pcts = list(d["pcts"]); keep = [10, 25, 50, 75, 90]
R = d["reward"][:, [pcts.index(q) for q in keep]].astype(np.float32)
np.savez(dst, block=d["block"], base_fee=d["base_fee"].astype(np.float32), next_base=d["next_base"].astype(np.float32),
         gas_used=d["gas_used"].astype(np.float32), R=R, pcts=np.array(keep))
print(dst, R.shape)
